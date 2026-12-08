"""Edit operations. Each edit is a JSON-serialisable dict, so a session can replay it on the original weights.

    {"op": "tensor", "name": P, "mode": "set"|"add"|"scale", "value": v, "index": [...]}
    {"op": "rows",   "name": P, "select": {...}, "mode": "zero"|"scale"|"mean"|"shrink", "value": v}
    {"op": "lowrank", "name": P, "rank": r}            (or "rho": fraction of the full rank)

index: one entry for each dimension: an int, a list of ints, {"range": [a, b]} or null (all).
select (rows): {"ids": [...]}, {"count_max": k}, {"count_min": k}, or {} (all rows). Counts come from the task.
"""
import numpy as np
import torch


class EditError(Exception):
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


@torch.no_grad()
def apply(model, edit, counts_of):
    op = edit.get('op')
    p = param(model, edit.get('name'))
    before = p.detach().clone()
    if op == 'tensor':
        idx = parse_index(edit.get('index'), p.shape)
        v = torch.as_tensor(edit['value'], dtype=p.dtype)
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
        ids = torch.as_tensor(select_rows(edit, p.shape[0], counts))
        mode = edit.get('mode', 'zero')
        if mode == 'zero':
            p[ids] = 0
        elif mode == 'scale':
            p[ids] *= float(edit['value'])
        elif mode == 'mean':
            keep = torch.ones(p.shape[0], dtype=torch.bool)
            keep[ids] = False
            if counts is not None:
                keep &= torch.as_tensor(counts > 0)
            if keep.sum() == 0:
                raise EditError('No rows left to take the mean from.')
            p[ids] = before[keep].mean(0)
        elif mode == 'shrink':
            if counts is None:
                raise EditError('shrink needs training counts for %r.' % edit['name'])
            k = float(edit.get('value', 3))
            c = torch.as_tensor(counts, dtype=p.dtype)[ids]
            p[ids] *= (c / (c + k)).unsqueeze(1)
        else:
            raise EditError('mode must be zero, scale, mean or shrink.')
    elif op == 'lowrank':
        if p.dim() != 2:
            raise EditError('lowrank needs a 2-D parameter.')
        u, s, vh = torch.linalg.svd(before.float(), full_matrices=False)
        r = int(edit['rank']) if 'rank' in edit else max(1, int(round(float(edit['rho']) * s.numel())))
        r = max(1, min(r, s.numel()))
        p.copy_(((u[:, :r] * s[:r]) @ vh[:r]).to(p.dtype))
    else:
        raise EditError('op must be tensor, rows or lowrank.')
    d = (p - before).float()
    return {'n_elements_changed': int((d != 0).sum()), 'l2_change': round(float(d.norm()), 6)}
