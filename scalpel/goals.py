"""What the model must do, and how its output is scored. One class for each kind of task:

  class    one class for each sample                (y: whole numbers from 0)
  labels   several yes/no labels for each sample    (y: a 0/1 table, one column for each label)
  number   regression, one or more numbers          (y: numbers)
  score    any other task, for example text generation or segmentation: the task file gives score(y, output)
"""
import numpy as np
import torch

from .errors import ScalpelError
from .metrics import METRICS, bootstrap_delta, bootstrap_mean, margin, mcnemar, metrics

LOWER_IS_BETTER = ('mae', 'rmse')


def _r(x, d=5):
    return round(float(x), d)


def _need_logits(out, what):
    if out.numel() and float(out.min()) >= 0 and float(out.max()) <= 1:
        raise ScalpelError('The model gives %s between 0 and 1. Scalpel needs the values before the sigmoid (logits): '
                           'return them in forward(), for example with torch.logit(p).' % what)


class Classes:
    kind, guard_metric = 'class', 'mcc'

    def __init__(self, y, names, outputs=None):
        y = np.asarray(y)
        if y.ndim != 1 or y.dtype.kind not in 'biuf' or (y != np.round(y)).any() or (len(y) and y.min() < 0):
            raise ScalpelError("Class labels must be whole numbers from 0, one for each sample. Other tasks: "
                               "'kind': 'number' in load_data() for regression, a table of 0 and 1 for several labels, "
                               "or score(y, output) in the task file for anything else.")
        self.y = y.astype(np.int64)
        self.k = max(len(names or []), int(self.y.max()) + 1, outputs or 0)

    def output(self, out, first=False):
        if out.dim() == 2 and out.shape[1] == 1:
            out = out[:, 0]
        if out.dim() == 1 and self.k == 2:                       # one output: positive means class 1
            if first:
                _need_logits(out, 'one value')
            return torch.stack([torch.zeros_like(out), out], 1)
        if out.dim() != 2:
            raise ScalpelError('A classifier must give logits of shape (batch, classes); got %s. For another kind of '
                               'model define score(y, output) in the task file.' % (tuple(out.shape),))
        if first and out.shape[1] < self.k:
            raise ScalpelError('The model has %d outputs, but the labels need %d classes.' % (out.shape[1], self.k))
        return out

    def metrics(self, y, out):
        return metrics(y, out.argmax(1), self.k)

    def compare(self, y, a, b):
        a, b = a.argmax(1) == y, b.argmax(1) == y
        return {'n_fixed': int((~a & b).sum()), 'n_broken': int((a & ~b).sum())}

    def order(self, y, out):
        """Wrong samples and how wrong they are."""
        return out.argmax(1) != y, -margin(out, y)

    def show(self, y, out):
        return {'label': int(y), 'pred': int(out.argmax())}

    def final_test(self, y, a, b, guard_metric, n_boot):
        a, b = a.argmax(1), b.argmax(1)
        tested = [m for m in dict.fromkeys([guard_metric, 'acc', 'f1']) if m in METRICS]
        return {'mcnemar': mcnemar(y, a, b),
                'bootstrap': {m: bootstrap_delta(y, a, b, self.k, m, n_boot=n_boot) for m in tested}}


class Labels:
    kind, guard_metric, k = 'labels', 'mcc', None

    def __init__(self, y, names, outputs=None):
        y = np.asarray(y)
        if y.ndim != 2 or not np.isin(y, (0, 1)).all():
            raise ScalpelError('For several labels, y must be a table of 0 and 1: one row for each sample, one column '
                               'for each label.')
        self.y, self.n_labels = y.astype(np.int64), y.shape[1]

    def output(self, out, first=False):
        if out.dim() != 2 or out.shape[1] != self.n_labels:
            raise ScalpelError('The model must give one logit for each of the %d labels; got shape %s.'
                               % (self.n_labels, tuple(out.shape)))
        if first:
            _need_logits(out, 'values')
        return out

    def metrics(self, y, out):
        """acc: share of samples with all labels right. mcc and micro_f1: over all single yes/no answers."""
        p = (out > 0).astype(np.int64)
        flat = metrics(y.ravel(), p.ravel(), 2)
        tp, wrong = (p & y).sum(0), (p != y).sum(0)
        f1 = np.where(2 * tp + wrong > 0, 2 * tp / np.maximum(2 * tp + wrong, 1), 0.0)
        return {'n': len(y), 'acc': round(100 * float((p == y).all(1).mean()), 3), 'label_acc': flat['acc'],
                'macro_f1': round(100 * float(f1.mean()), 3), 'micro_f1': flat['f1'], 'mcc': flat['mcc']}

    def compare(self, y, a, b):
        a, b = ((a > 0) == y).all(1), ((b > 0) == y).all(1)
        return {'n_fixed': int((~a & b).sum()), 'n_broken': int((a & ~b).sum())}

    def order(self, y, out):
        bad = (out > 0) != y
        return bad.any(1), np.where(bad, np.abs(out), 0).max(1)

    def show(self, y, out):
        return {'label': np.where(y == 1)[0].tolist(), 'pred': np.where(out > 0)[0].tolist()}

    def final_test(self, y, a, b, guard_metric, n_boot):
        ra, rb = (a > 0) == y, (b > 0) == y
        return {'mcnemar': mcnemar(np.ones(len(y), bool), ra.all(1), rb.all(1)),
                'bootstrap': {'label_acc': bootstrap_mean(100.0 * (rb.mean(1) - ra.mean(1)), n_boot)}}


class Numbers:
    kind, guard_metric, k = 'number', 'r2', None

    def __init__(self, y, names, outputs=None):
        y = np.asarray(y)
        if y.dtype.kind not in 'biuf' or y.ndim not in (1, 2) or not np.isfinite(y).all():
            raise ScalpelError('For regression, y must hold finite numbers of shape (N,) or (N, outputs).')
        self.y = y.astype(np.float64)

    def output(self, out, first=False):
        shape = (out.shape[0],) + self.y.shape[1:]
        if out.numel() != int(np.prod(shape)):
            raise ScalpelError('The model must give one number for each value of y; got shape %s for y of shape %s.'
                               % (tuple(out.shape), shape))
        return out.reshape(shape)

    def metrics(self, y, out):
        e = (out - y).reshape(len(y), -1)
        spread = ((y - y.mean(0)) ** 2).reshape(len(y), -1).mean(0)
        r2 = 1 - (e ** 2).mean(0) / np.where(spread > 0, spread, np.inf)
        return {'n': len(y), 'mae': _r(np.abs(e).mean()), 'rmse': _r(np.sqrt((e ** 2).mean())), 'r2': _r(r2.mean())}

    def _error(self, y, out):
        return np.abs(out - y).reshape(len(y), -1).mean(1)

    def compare(self, y, a, b):
        a, b = self._error(y, a), self._error(y, b)
        return {'n_better': int((b < a).sum()), 'n_worse': int((b > a).sum())}

    def order(self, y, out):
        e = self._error(y, out)
        return np.ones(len(y), bool), e

    def show(self, y, out):
        return {'label': np.round(y, 4).tolist(), 'pred': np.round(out, 4).tolist()}

    def final_test(self, y, a, b, guard_metric, n_boot):
        ea, eb = self._error(y, a), self._error(y, b)
        return {**self.compare(y, a, b), 'bootstrap': {'mae': bootstrap_mean(eb - ea, n_boot)}}


class Scores:
    """The task file scores each sample; higher is better. The stored output is the score."""
    kind, guard_metric, k = 'score', 'score', None

    def __init__(self, y, names, outputs=None):
        if isinstance(y, (list, tuple)):
            self.y = np.empty(len(y), dtype=object)
            self.y[:] = y
        else:
            self.y = np.asarray(y)
            if self.y.dtype.kind in 'iu':
                self.y = self.y.astype(np.int64)                 # on Windows integers can have 32 bits

    def output(self, out, first=False):
        if out.dim() != 1:
            raise ScalpelError('score(y, output) must return one number for each sample; got shape %s.'
                               % (tuple(out.shape),))
        return out

    def metrics(self, y, out):
        return {'n': len(y), 'score': _r(out.mean())}

    def compare(self, y, a, b):
        return {'n_better': int((b > a).sum()), 'n_worse': int((b < a).sum())}

    def order(self, y, out):
        return np.ones(len(y), bool), -out

    def show(self, y, out):
        return {'score': _r(out)}

    def final_test(self, y, a, b, guard_metric, n_boot):
        return {**self.compare(y, a, b), 'bootstrap': {'score': bootstrap_mean(b - a, n_boot)}}


GOALS = {g.kind: g for g in (Classes, Labels, Numbers, Scores)}


def find_kind(y):
    """The kind of the task from its labels, if load_data() does not give 'kind'."""
    y = np.asarray(y)
    if y.dtype.kind not in 'biuf':
        raise ScalpelError("'y' must hold numbers. For other targets define score(y, output) in the task file.")
    if y.ndim == 2 and np.isin(y, (0, 1)).all():
        if (y.sum(1) == 1).all():
            raise ScalpelError("Each row of y has exactly one label. Give class numbers (y.argmax(1)), or add "
                               "'kind': 'labels' to load_data() if each label is a separate yes/no answer.")
        return 'labels'
    return 'number' if y.dtype.kind == 'f' and (y != np.round(y)).any() else 'class'


def make_goal(data, has_score, outputs=None):
    y = data['y']
    kind = 'score' if has_score else data.get('kind')
    if kind is None and np.ndim(y) == 2 and np.shape(y)[1] == 1:
        y = np.asarray(y)[:, 0]
    kind = kind or find_kind(y)
    if kind not in GOALS:
        raise ScalpelError("'kind' must be one of %s." % sorted(GOALS))
    if kind == 'score' and not has_score:
        raise ScalpelError("'kind': 'score' needs the function score(y, output) in the task file.")
    return GOALS[kind](y, data.get('class_names'), outputs)
