"""Read-only instruments. They see diag samples one by one and guard only as aggregate metrics."""
import numpy as np
import torch

from . import edits as E
from .errors import ScalpelError


def _r(x, d=4):
    return round(float(x), d)


def overview(s, name_filter=None, max_parameters=300):
    params = []
    for name, p in s.model.named_parameters():
        if name_filter and name_filter not in name:
            continue
        params.append({'name': name, 'shape': list(p.shape), 'numel': int(p.numel()),
                       'has_training_counts': name in s.task.data['counts']})
    mods = [{'name': n, 'type': type(m).__name__} for n, m in s.model.named_modules() if n and not list(m.children())]
    return {'model': type(s.model).__name__, 'n_parameters': int(sum(p.numel() for p in s.model.parameters())),
            'parameters': params[:max_parameters], 'n_parameter_tensors_listed': len(params),
            'leaf_modules': mods[:200], 'n_leaf_modules': len(mods), 'kind': s.goal.kind, 'classes': s.k,
            'class_names': s.task.data.get('class_names'),
            'parts': s.part_sizes(), 'guard_rule': s.cfg.get('guard_rule'), 'guard_metric': s.cfg['guard_metric'],
            'allow_finetune': s.cfg.get('allow_finetune', False),
            'metrics': {p: {'original': s.metrics_of('original', p), 'committed': s.metrics_of('committed', p),
                            'working': s.metrics_of('working', p)} for p in ('diag', 'guard')},
            'committed_edits': len(s.state['committed']), 'pending_edits': len(s.state['pending'])}


def get_metrics(s, part='diag'):
    return {w: s.metrics_of(w, part) for w in ('original', 'committed', 'working')}


def per_class(s, part='diag'):
    idx = s.rows(part)
    y, lg = s.y[idx], s.cached_logits('working', part)
    out = []
    if s.goal.kind == 'labels':
        for c in range(y.shape[1]):
            t, p = y[:, c] == 1, lg[:, c] > 0
            out.append({'label': c, 'n_yes': int(t.sum()), 'n_predicted_yes': int(p.sum()),
                        'recall': _r(100 * p[t].mean() if t.any() else 0, 2),
                        'precision': _r(100 * t[p].mean() if p.any() else 0, 2)})
        return {'part': part, 'labels': out}
    if s.goal.kind != 'class':
        raise ScalpelError('per_class needs a task with classes or labels.')
    pred = lg.argmax(1)
    for c in range(s.k):
        m = y == c
        out.append({'class': c, 'n': int(m.sum()), 'recall': _r(100 * (pred[m] == c).mean() if m.any() else 0, 2),
                    'predicted_as': np.bincount(pred[m], minlength=s.k).tolist()})
    return {'part': part, 'classes': out}


def list_errors(s, true_class=None, pred_class=None, sort='confident', limit=20, offset=0):
    idx = s.rows('diag')
    lg = s.cached_logits('working', 'diag')
    y = s.y[idx]
    wrong, size = s.goal.order(y, lg)
    sel = np.where(wrong)[0]
    if true_class is not None or pred_class is not None:
        if s.goal.kind != 'class':
            raise ScalpelError('true_class and pred_class need a task with classes.')
        pred = lg.argmax(1)
        sel = sel[((y[sel] == true_class) | (true_class is None)) & ((pred[sel] == pred_class) | (pred_class is None))]
    order = np.argsort(-size[sel]) if sort == 'confident' else np.argsort(size[sel])
    sel = sel[order][offset:offset + limit]
    rows = []
    for j in sel:
        d = s.task.describe(idx[j])
        size_name = {'class': 'margin', 'labels': 'margin', 'number': 'error'}.get(s.goal.kind)
        size_info = {size_name: _r(size[j] if size_name == 'error' else -size[j])} if size_name else {}
        rows.append({'id': int(idx[j]), **s.goal.show(y[j], lg[j]), **size_info, 'preview': d[:160] if d else None})
    return {('n_errors' if s.goal.kind in ('class', 'labels') else 'n_samples'): int(wrong.sum()), 'rows': rows}


def show_sample(s, id):
    if id not in set(s.rows('diag').tolist()):
        raise ScalpelError('Only diag samples can be shown.')
    lg = s.logits(s.working(), np.array([id]))[0]
    lg0 = s.logits(s.model_with([]), np.array([id]))[0]
    return {'id': id, **s.goal.show(s.y[id], lg), 'logits': [_r(v) for v in np.atleast_1d(lg)],
            'logits_original': [_r(v) for v in np.atleast_1d(lg0)], 'description': s.task.describe(id)}


def weight_read(s, name, index=None, max_values=50):
    p = E.param(s.working(), name).detach().float().cpu()
    p0 = s.original_param(name).float()
    sl = p[E.parse_index(index, p.shape)] if index is not None else p
    flat = sl.flatten()
    return {'name': name, 'shape': list(p.shape), 'mean': _r(p.mean()), 'std': _r(p.std()) if p.numel() > 1 else 0.0,
            'min': _r(p.min()), 'max': _r(p.max()), 'l2': _r(p.norm()),
            'frac_zero': _r((p == 0).float().mean()), 'changed_vs_original': int((p != p0).sum()),
            'values': [_r(v) for v in flat[:max_values].tolist()], 'n_values_in_slice': int(flat.numel())}


def weight_stats(s, min_numel=1, name_filter=None):
    """Short statistics of every parameter tensor: norm, spread, zeros, and for 2-D tensors the dead rows."""
    out = []
    for name, p in s.working().named_parameters():
        if p.numel() < min_numel or (name_filter and name_filter not in name):
            continue
        w = p.detach().float()
        d = {'name': name, 'shape': list(w.shape), 'l2': _r(w.norm()), 'mean': _r(w.mean()),
             'std': _r(w.std()) if w.numel() > 1 else 0.0, 'frac_zero': _r((w == 0).float().mean())}
        if w.dim() == 2:
            rn = w.norm(dim=1)
            d.update({'rows': int(w.shape[0]), 'rows_all_zero': int((rn == 0).sum()),
                      'row_norm_median': _r(rn.median()), 'row_norm_max': _r(rn.max())})
        out.append(d)
    return {'parameters': out}


def row_stats(s, name, buckets=(0, 1, 2, 5, 10, 50)):
    """Row norms of a 2-D parameter. With training counts: grouped by how often the row was trained."""
    w = E.param(s.working(), name).detach().float().cpu()
    if w.dim() != 2:
        raise ScalpelError('row_stats needs a 2-D parameter.')
    rn = w.norm(dim=1).cpu().numpy()
    w0 = s.original_param(name).float()
    out = {'name': name, 'rows': int(w.shape[0]), 'row_norm_mean': _r(rn.mean()), 'row_norm_std': _r(rn.std())}
    c = s.counts_of(name)
    if c is None:
        out['note'] = 'No training counts for this parameter in the task.'
        return out
    edges = list(buckets) + [np.inf]
    groups = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (c >= a) & (c < b)
        if m.any():
            groups.append({'count_from': a, 'count_below': None if b == np.inf else b, 'n_rows': int(m.sum()),
                           'row_norm_mean': _r(rn[m].mean())})
    out.update({'groups': groups, 'rows_with_count_0': int((c == 0).sum()),
                'changed_rows_vs_original': int(((w - w0).abs().sum(1) > 0).sum())})
    return out


@torch.no_grad()
def activation_stats(s, module, max_samples=512):
    """Output statistics of one module on diag samples: mean, spread and units that never change ('dead')."""
    mods = dict(s.working().named_modules())
    if module not in mods:
        raise ScalpelError('No module %r. See leaf_modules in overview.' % module)
    acc = {}                                             # running sums: memory does not grow with the data

    def hook(_, __, out):
        if isinstance(out, dict):
            out = next(iter(out.values()))           # Hugging Face outputs: first field
        o = out[0] if isinstance(out, (tuple, list)) else out
        o = (o.dequantize() if o.is_quantized else o).detach().double().reshape(-1, o.shape[-1])
        for k, v in (('n', torch.tensor(float(o.shape[0]))), ('s', o.sum(0)), ('ss', (o * o).sum(0)),
                     ('zero', (o == 0).sum(0).double()), ('mn', o.min(0).values), ('mx', o.max(0).values)):
            v = v.cpu()
            if k not in acc:
                acc[k] = v
            elif k == 'mn':
                acc[k] = torch.minimum(acc[k], v)
            elif k == 'mx':
                acc[k] = torch.maximum(acc[k], v)
            else:
                acc[k] = acc[k] + v
    h = mods[module].register_forward_hook(hook)
    try:
        s.logits(s.working(), s.rows('diag')[:max_samples])
    finally:
        h.remove()
    if not acc:
        raise ScalpelError('The module %r was not used in the forward pass.' % module)
    n = float(acc['n'])
    mean = acc['s'] / n
    var = (acc['ss'] / n - mean ** 2).clamp(min=0)
    return {'module': module, 'units': int(mean.numel()), 'n_vectors': int(n), 'mean': _r(mean.mean()),
            'std': _r((acc['ss'].sum() / (n * mean.numel()) - mean.mean() ** 2).clamp(min=0).sqrt()),
            'dead_units': int((acc['mx'] - acc['mn'] < 1e-6).sum()),
            'frac_zero': _r(acc['zero'].sum() / (n * mean.numel())),
            'unit_std_median': _r(var.sqrt().median()),
            'largest_mean_units': torch.argsort(mean.abs(), descending=True)[:10].tolist()}


def logit_shift_scan(s, class_index=1, shifts=(-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2)):
    """Diag metrics if a constant were added to one output (a decision-threshold scan). No weight change."""
    if s.goal.kind == 'score':
        raise ScalpelError('logit_shift_scan does not work with score(y, output).')
    lg = s.cached_logits('working', 'diag')
    y = s.y[s.rows('diag')]
    out = []
    for d in shifts:
        l2 = lg.copy()
        if l2.ndim == 1:
            l2 += d
        else:
            l2[:, class_index] += d
        m = s.goal.metrics(y, l2)
        out.append({'shift': d, **{k: m[k] for k in ('acc', 'f1', 'micro_f1', 'mcc', 'mae', 'rmse', 'r2') if k in m}})
    return {'class_index': class_index, 'scan': out}
