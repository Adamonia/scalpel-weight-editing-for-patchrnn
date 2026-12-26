"""Metrics and tests. The other kinds of tasks are in goals.py."""
import math

import numpy as np

METRICS = ('acc', 'f1', 'mcc', 'macro_f1')


def confusion(y, pred, k):
    return np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)


def metrics(y, pred, k=None):
    """F1 is the F1 of class 1 for two classes, else the macro F1. MCC is the multi-class MCC."""
    y, pred = np.asarray(y), np.asarray(pred)
    k = k or int(max(y.max(initial=0), pred.max(initial=0)) + 1)
    c = confusion(y, pred, k)
    n = c.sum()
    tp = np.diag(c).astype(float)
    p_sum, t_sum = c.sum(0).astype(float), c.sum(1).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        prec = np.where(p_sum > 0, tp / p_sum, 0.0)
        rec = np.where(t_sum > 0, tp / t_sum, 0.0)
        f1s = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    cov = n * tp.sum() - (p_sum * t_sum).sum()
    den = math.sqrt(max(n * n - (p_sum ** 2).sum(), 0) * max(n * n - (t_sum ** 2).sum(), 0))
    out = {'n': int(n), 'acc': round(100 * tp.sum() / max(n, 1), 3),
           'macro_f1': round(100 * f1s.mean(), 3), 'mcc': round(cov / den, 5) if den else 0.0}
    if k == 2:
        out.update({'tp': int(c[1, 1]), 'fp': int(c[0, 1]), 'fn': int(c[1, 0]), 'tn': int(c[0, 0]),
                    'precision': round(100 * prec[1], 3), 'recall': round(100 * rec[1], 3),
                    'f1': round(100 * f1s[1], 3)})
    else:
        out['f1'] = out['macro_f1']
    return out


def margin(logits, y):
    """Logit of the true class minus the largest other logit. Positive = correct."""
    lg = np.asarray(logits, dtype=np.float64)
    true = lg[np.arange(len(y)), y]
    other = lg.copy()
    other[np.arange(len(y)), y] = -np.inf
    return true - other.max(1)


def _metric_from_conf(c, metric):
    """One metric from a confusion matrix (rows: true class, columns: predicted class)."""
    n = c.sum()
    tp = np.diag(c).astype(float)
    p_sum, t_sum = c.sum(0).astype(float), c.sum(1).astype(float)
    if metric == 'acc':
        return 100 * tp.sum() / max(n, 1)
    if metric == 'mcc':
        den = np.sqrt(max(n * n - (p_sum ** 2).sum(), 0) * max(n * n - (t_sum ** 2).sum(), 0))
        return (n * tp.sum() - (p_sum * t_sum).sum()) / den if den else 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        prec = np.where(p_sum > 0, tp / p_sum, 0.0)
        rec = np.where(t_sum > 0, tp / t_sum, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    if metric == 'f1' and len(c) == 2:
        return 100 * f1[1]
    return 100 * f1.mean()


def bootstrap_delta(y, pred_a, pred_b, k, metric, n_boot=10000, seed=12345):
    """Paired bootstrap of metric(b) - metric(a): 95 % interval and two-sided p.
    The samples are resampled through the counts of the (label, pred_a, pred_b) cells, so the cost does not
    grow with the number of samples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    base = metrics(y, pred_b, k)[metric] - metrics(y, pred_a, k)[metric]
    cells, counts = np.unique((np.asarray(y) * k + pred_a) * k + pred_b, return_counts=True)
    t, a = cells // (k * k), (cells // k) % k
    b = cells % k
    draws = rng.multinomial(n, counts / n, size=n_boot)
    d = np.empty(n_boot)
    for i in range(n_boot):
        w = draws[i]
        ca = np.bincount(t * k + a, weights=w, minlength=k * k).reshape(k, k)
        cb = np.bincount(t * k + b, weights=w, minlength=k * k).reshape(k, k)
        d[i] = _metric_from_conf(cb, metric) - _metric_from_conf(ca, metric)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {'delta': round(base, 4), 'ci95': [round(float(np.percentile(d, 2.5)), 4),
                                              round(float(np.percentile(d, 97.5)), 4)],
            'p_two_sided': round(max(p, 1.0 / n_boot), 5)}


def bootstrap_mean(d, n_boot=10000, seed=12345):
    """Paired bootstrap of the mean of d (one difference for each sample): 95 % interval and two-sided p."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=np.float64)
    step = max(1, 20_000_000 // max(len(d), 1))
    m = np.concatenate([d[rng.integers(0, len(d), (min(step, n_boot - a), len(d)))].mean(1)
                        for a in range(0, n_boot, step)])
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return {'delta': round(float(d.mean()), 5), 'ci95': [round(float(np.percentile(m, 2.5)), 5),
                                                         round(float(np.percentile(m, 97.5)), 5)],
            'p_two_sided': round(max(p, 1.0 / n_boot), 5)}


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on the samples that one prediction gets right and the other wrong."""
    a_ok, b_ok = pred_a == y, pred_b == y
    fixed, broken = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    m = fixed + broken
    if m == 0:
        return {'fixed': 0, 'broken': 0, 'p': 1.0}
    k = min(fixed, broken)
    logs = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * math.log(2) for i in range(k + 1)]
    p = min(1.0, 2 * sum(math.exp(v) for v in logs))
    return {'fixed': fixed, 'broken': broken, 'p': round(p, 6)}
