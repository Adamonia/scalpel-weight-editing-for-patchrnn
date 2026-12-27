"""Edit operations. Each edit is a JSON-serialisable dict, so a session can replay it on the original weights.

    {"op": "tensor", "name": P, "mode": "set"|"add"|"scale", "value": v, "index": [...]}
    {"op": "rows",   "name": P, "select": {...}, "mode": "zero"|"scale"|"mean"|"shrink", "value": v}
    {"op": "lowrank", "name": P, "rank": r}            (or "rho": fraction of the full rank)
    {"op": "vector", "name": P, "axis": d, "mode": "set"|"add"|"scale", "values": [...]}
    {"op": "trained", "name": P, "file": F}             (made only by finetune; see scalpel/training.py)

vector: one value for each entry of dimension d, for example one factor for each channel or each neuron. It also
works on buffers, for example the running mean and variance of a batch normalization layer.

value (tensor): a number, or a nested list with the shape of the indexed region.
index: one entry for each dimension: an int, a list of ints, {"range": [a, b]} or null (all).
select (rows): {"ids": [...]}, {"count_max": k}, {"count_min": k}, or {} (all rows). Counts come from the task.
"""
import os

import numpy as np
import torch

from .errors import ScalpelError
from .int8 import int8_layers


class EditError(ScalpelError):
    pass


def param(model, name):
    p = dict(model.named_parameters()).get(name)
    if p is None:
        p = dict(model.named_buffers()).get(name)
    if p is None:
        raise EditError('No parameter %r. Call overview for the names.' % name)
    return p


def parse_index(index, shape):
    if index is None:
        return tuple(slice(None) for _ in shape)
    if len(index) != len(shape):
        raise EditError('index needs %d entries (one for each dimension), got %d.' % (len(shape), len(index)))
    out = []
    for i, (e, n) in enumerate(zip(index, shape)):
        if e is None:
            out.append(slice(None))
        elif isinstance(e, dict) and 'range' in e:
            a, b = e['range']
            out.append(slice(int(a), int(b)))
        elif isinstance(e, list):
            out.append(torch.as_tensor([int(v) for v in e]))
        else:
            out.append(int(e))
    # Advanced indexing with more than one list mixes dimensions; allow one list only.
    if sum(isinstance(e, torch.Tensor) for e in out) > 1:
        raise EditError('Use a list in one dimension only; use ranges in the others.')
    return tuple(out)


def select_rows(edit, n_rows, counts):
    sel = edit.get('select') or {}
    if 'ids' in sel:
        ids = np.asarray(sel['ids'], dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= n_rows):
            raise EditError('Row id out of range 0..%d.' % (n_rows - 1))
        return ids
    if 'count_max' in sel or 'count_min' in sel:
        if counts is None:
            raise EditError('No training counts for %r in the task; select rows by "ids".' % edit['name'])
        c = counts
        ok = np.ones(n_rows, dtype=bool)
        if 'count_max' in sel:
            ok &= c <= sel['count_max']
        if 'count_min' in sel:
            ok &= c >= sel['count_min']
        return np.where(ok)[0]
    return np.arange(n_rows)


def region(model, edit, counts_of):
    """Index of the part of the parameter that the edit can change: undo needs a copy of this part only."""
    p = param(model, edit.get('name'))
    op = edit.get('op')
    if op == 'tensor':
        idx = parse_index(edit.get('index'), p.shape)
        return tuple(i.to(p.device) if isinstance(i, torch.Tensor) else i for i in idx)
    if op == 'rows' and p.dim() == 2 and (edit.get('select') or {}):
        ids = select_rows(edit, p.shape[0], counts_of(edit['name']))
        return (torch.as_tensor(ids, device=p.device),)
    return (Ellipsis,)                                           # also for a parameter that is one number


def _need_value(edit):
    if 'value' not in edit or edit['value'] is None:
        raise EditError('mode %r needs a value.' % edit.get('mode'))
    return float(edit['value'])


def apply(model, edit, counts_of):
    """Apply one edit in place. Errors from bad arguments (index, shape) become EditError."""
    try:
        _apply(model, edit, counts_of)
    except (IndexError, RuntimeError, ValueError, KeyError) as exc:
        raise EditError('The edit cannot be applied: %s: %s' % (type(exc).__name__, exc))
    for m in int8_layers(model):
        m.sync()                                                 # rounds the edited weight to int8 steps


@torch.no_grad()
def _apply(model, edit, counts_of):
    op = edit.get('op')
    p = param(model, edit.get('name'))
    if isinstance(p, torch.nn.Parameter) and not p.is_floating_point():
        raise EditError('%r is stored as %s and cannot be edited. Load the model without this compression.'
                        % (edit['name'], str(p.dtype).replace('torch.', '')))
    if op == 'tensor':
        idx = parse_index(edit.get('index'), p.shape)
        idx = tuple(i.to(p.device) if isinstance(i, torch.Tensor) else i for i in idx)
        if isinstance(edit.get('value'), list):                  # one number for each element of the region
            v = torch.as_tensor(edit['value'], dtype=p.dtype, device=p.device)
            if v.shape != p[idx].shape:
                raise EditError('value has shape %s, the region has shape %s.' % (tuple(v.shape), tuple(p[idx].shape)))
            if not torch.isfinite(v).all():
                raise EditError('values must be finite.')
        else:
            v = torch.as_tensor(_need_value(edit), dtype=p.dtype, device=p.device)
        mode = edit.get('mode', 'set')
        if mode == 'set':
            p[idx] = v
        elif mode == 'add':
            p[idx] += v
        elif mode == 'scale':
            p[idx] *= v
        else:
            raise EditError('mode must be set, add or scale.')
    elif op == 'rows':
        if p.dim() != 2:
            raise EditError('rows edits need a 2-D parameter (for example an embedding table).')
        counts = counts_of(edit['name'])
        ids = torch.as_tensor(select_rows(edit, p.shape[0], counts), device=p.device)
        mode = edit.get('mode', 'zero')
        if mode == 'zero':
            p[ids] = 0
        elif mode == 'scale':
            p[ids] *= _need_value(edit)
        elif mode == 'mean':
            keep = torch.ones(p.shape[0], dtype=torch.bool, device=p.device)
            keep[ids] = False
            if counts is not None:
                keep &= torch.as_tensor(counts > 0, device=p.device)
            if keep.sum() == 0:
                raise EditError('No rows left to take the mean from.')
            p[ids] = p[keep].mean(0)
        elif mode == 'shrink':
            if counts is None:
                raise EditError('shrink needs training counts for %r.' % edit['name'])
            k = float(edit.get('value', 3))
            c = torch.as_tensor(counts, dtype=p.dtype, device=p.device)[ids]
            p[ids] *= (c / (c + k)).unsqueeze(1)
        else:
            raise EditError('mode must be zero, scale, mean or shrink.')
    elif op == 'lowrank':
        if p.dim() != 2:
            raise EditError('lowrank needs a 2-D parameter.')
        u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
        r = int(edit['rank']) if 'rank' in edit else max(1, int(round(float(edit['rho']) * s.numel())))
        r = max(1, min(r, s.numel()))
        p.copy_(((u[:, :r] * s[:r]) @ vh[:r]).to(p.dtype))
    elif op == 'vector':
        axis = int(edit.get('axis', 0))
        if not 0 <= axis < p.dim():
            raise EditError('axis must be 0..%d.' % (p.dim() - 1))
        v = torch.as_tensor(edit.get('values') or [], dtype=p.dtype, device=p.device)
        if v.shape != (p.shape[axis],):
            raise EditError('values needs %d numbers, got %d.' % (p.shape[axis], v.numel()))
        if not torch.isfinite(v).all():
            raise EditError('values must be finite.')
        v = v.reshape([-1 if i == axis else 1 for i in range(p.dim())])
        mode = edit.get('mode', 'scale')
        if mode == 'scale':
            p *= v
        elif mode == 'add':
            p += v
        elif mode == 'set':
            p.copy_(v.expand_as(p))
        else:
            raise EditError('mode must be set, add or scale.')
    elif op == 'trained':
        if not os.path.exists(edit['file']):
            raise EditError('The file with the trained weights is missing: %s' % edit['file'])
        p.copy_(torch.load(edit['file'], map_location=p.device, weights_only=True))
    else:
        raise EditError('op must be tensor, rows, lowrank or vector.')
