"""The task file: the only place where a model and a dataset are connected to Scalpel.

A task file is a Python file with two required functions and some optional ones:

    def load_model():
        '''Return a trained torch.nn.Module (weights loaded).'''

    def load_data():
        '''Return a dict:
             'inputs': array or tensor of shape (N, ...), or a dict of such arrays (all with N rows)
             'y':      class numbers (N,), a 0/1 table (N, labels) for several labels, or numbers for regression
           optional:
             'part':   ints 0 (diag), 1 (guard), 2 (holdout), shape (N,); else a split stratified by class is made
             'counts': {parameter name: array of training counts, one value for each row}
             'class_names': list of str
             'kind': 'class', 'labels' or 'number', if it cannot be seen from y (see scalpel/goals.py)
        '''

    # optional
    def forward(model, batch):      # default: model(**batch) for a dict, else model(batch)
        return logits               # shape (B, n_classes); for two classes also (B,)
    def score(y, output):           # any other task: one number for each sample, higher is better
        return ...
    def describe(i):                # text shown by show_sample for row i
        return '...'
    def extra_metrics(y, logits):   # more metrics: {name: float}; usable as --guard-metric
        return {'recall_class_3': ...}
    def guard(part, before, after): # own commit rule; before/after are metric dicts of 'diag' or 'guard'
        return True                 # or (False, 'reason')

Only the test data are given to Scalpel. 'counts' is how often each row of an embedding
table occurred in the training data; the edits and instruments for rows use it.
"""
import importlib.util
import os
import sys

import numpy as np
import torch

from .errors import ScalpelError
from .int8 import make_editable


class TaskError(ScalpelError):
    pass


def load_task(path):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise TaskError('Task file not found: %s' % path)
    spec = importlib.util.spec_from_file_location('scalpel_task_%d' % abs(hash(path)), path)
    mod = importlib.util.module_from_spec(spec)
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)        # the task file can import modules next to it
    _in_dir(folder, spec.loader.exec_module, mod)
    for fn in ('load_model', 'load_data'):
        if not hasattr(mod, fn):
            raise TaskError('The task file must define %s().' % fn)
    return Task(mod, path)


def _in_dir(folder, fn, *a):
    """Run fn in the folder of the task file, so relative paths in the task file work."""
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        return fn(*a)
    finally:
        os.chdir(cwd)


def _rows(x, idx):
    if isinstance(x, dict):
        return {k: _rows(v, idx) for k, v in x.items()}
    if isinstance(x, torch.Tensor):
        return x[torch.as_tensor(idx)]
    a = np.asarray(x, dtype=object) if isinstance(x, list) else np.asarray(x)
    if a.dtype.kind in 'biuf':
        return torch.as_tensor(a[idx])
    return [a[i] for i in idx]          # text or other objects: the task forward() handles them


def _n_rows(x):
    if isinstance(x, dict):
        ns = {len(v) for v in x.values()}
        if len(ns) != 1:
            raise TaskError('All input arrays must have the same number of rows.')
        return ns.pop()
    return len(x)


class Task:
    def __init__(self, mod, path):
        self.mod, self.path = mod, path
        self._data = None

    def _in_dir(self, fn, *a):
        return _in_dir(os.path.dirname(self.path), fn, *a)

    def model(self):
        m = self._in_dir(self.mod.load_model)
        if not isinstance(m, torch.nn.Module):
            raise TaskError('load_model() must return a torch.nn.Module.')
        for name, p in m.named_parameters():
            if type(p) is not torch.nn.Parameter:                 # for example bitsandbytes or torchao
                raise TaskError('The parameter %r is compressed or split by another library (%s). Load the model '
                                'without it.' % (name, type(p).__name__))
        return make_editable(m.eval())

    @property
    def data(self):
        if self._data is None:
            d = self._in_dir(self.mod.load_data)
            if 'inputs' not in d or 'y' not in d:
                raise TaskError("load_data() must return a dict with 'inputs' and 'y'.")
            if _n_rows(d['inputs']) != len(d['y']):
                raise TaskError("'inputs' and 'y' have a different number of rows.")
            d.setdefault('counts', {})
            d['counts'] = {k: np.asarray(v) for k, v in d['counts'].items()}
            self._data = d
        return self._data

    def batch(self, idx):
        return _rows(self.data['inputs'], idx)

    def forward(self, model, batch):
        if hasattr(self.mod, 'forward'):
            out = self.mod.forward(model, batch)
        elif isinstance(batch, dict):
            out = model(**batch)
        else:
            out = model(batch)
        if hasattr(out, 'logits'):
            out = out.logits
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out

    @property
    def has_score(self):
        return hasattr(self.mod, 'score')

    def score(self, y, out):
        """The task function score(y, output): one number for each sample."""
        return torch.as_tensor(self._in_dir(self.mod.score, y, out))

    def extra_metrics(self, y, logits):
        """Metrics from the optional task function extra_metrics(y, logits) -> {name: float}."""
        if not hasattr(self.mod, 'extra_metrics'):
            return {}
        out = self._in_dir(self.mod.extra_metrics, y, logits)
        return {str(k): float(v) for k, v in out.items()}

    @property
    def custom_guard(self):
        return getattr(self.mod, 'guard', None)

    def describe(self, i):
        if hasattr(self.mod, 'describe'):
            return str(self._in_dir(self.mod.describe, int(i)))
        return None
