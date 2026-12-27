"""Gradient training inside a session. It is forbidden by default; 'scalpel init --allow-finetune' allows it.

The model is trained on the diag part only. Each learning rate gives one candidate, and the guard metric on the guard
part selects one of them. The result is a list of pending edits, so evaluate, commit and rollback treat it in the same
way as an edit that was written by hand.
"""
import os

import numpy as np
import torch
from torch.nn import functional as F

from .errors import ScalpelError
from .goals import LOWER_IS_BETTER
from .int8 import int8_layers

NOT_ALLOWED = ("Training is not allowed in this session (default): change the weights with the edit tools. "
               "The person who makes the session can allow it with 'scalpel init --allow-finetune'.")
LRS, EPOCHS, BATCH = (1e-5, 1e-4, 1e-3), 5, 32
FOLDER = 'trained'


def _loss(s, idx):
    """Loss of one batch of diag samples; it follows the kind of the task."""
    out = s.task.forward(s.model, s.batch(idx))
    y, kind = s.y[idx], s.goal.kind
    if kind == 'score':
        out = s.task.score(y, out)
    if not out.requires_grad:
        raise ScalpelError('Training needs a gradient, but the %s of the task has none: no torch.no_grad(), detach() or '
                           'argmax() on this way.' % ('score' if kind == 'score' else 'forward() output'))
    out = s.goal.output(out.float())
    if kind == 'score':
        return -out.mean()                                        # higher is better
    y = torch.as_tensor(y, device=out.device)
    if kind == 'class':
        return F.cross_entropy(out, y)
    return F.binary_cross_entropy_with_logits(out, y.float()) if kind == 'labels' else F.mse_loss(out, y.float())


def _train(s, params, lr, epochs):
    """Train the model of the session in place. Dropout is off and running statistics stay fixed (eval mode)."""
    idx, rng = s.rows('diag'), np.random.default_rng(s.cfg['seed'])
    size = min(BATCH, s.cfg['batch_size'])
    opt = torch.optim.Adam(params, lr=lr)
    recurrent = any(isinstance(m, torch.nn.RNNBase) for m in s.model.modules())      # CUDA code needs train mode for these
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=not recurrent):
        for _ in range(epochs):
            order = rng.permutation(idx)
            for a in range(0, len(order), size):
                opt.zero_grad()
                _loss(s, order[a:a + size]).backward()
                opt.step()


def finetune(s, lrs=None, epochs=None, name_filter=None):
    """Returns (edits, info). The weights of the session are the same before and after this call."""
    s.check_open()
    if not s.cfg.get('allow_finetune'):
        raise ScalpelError(NOT_ALLOWED)
    lrs, epochs = [float(x) for x in (lrs or LRS)], EPOCHS if epochs is None else int(epochs)
    if min(lrs) <= 0 or epochs < 1:
        raise ScalpelError('Learning rates must be above 0, and epochs must be 1 or more.')
    model, metric = s.working(), s.cfg['guard_metric']
    if int8_layers(model):
        raise ScalpelError('An int8 model cannot be trained. Its weights can only be edited.')
    named = {n: p for n, p in model.named_parameters() if p.is_floating_point() and (name_filter or '') in n}
    if not named:
        raise ScalpelError('No parameter name contains %r. Call overview for the names.' % name_filter)
    if any(p.dtype == torch.float16 for p in named.values()):
        raise ScalpelError('Training needs float32 or bfloat16 weights; this model has float16.')

    rows = {part: s.rows(part) for part in ('diag', 'guard')}
    sign = -1 if metric in LOWER_IS_BETTER else 1
    start = {n: p.detach().cpu().clone() for n, p in named.items()}
    flags = [(p, p.requires_grad) for p in model.parameters()]
    before = s.metrics_of('working', 'guard')[metric]
    best, kept, tried = before, None, []
    try:
        for p, _ in flags:
            p.requires_grad_(False)
        for p in named.values():
            p.requires_grad_(True)
        for lr in lrs:
            _train(s, list(named.values()), lr, epochs)
            row = {part: s.score(s.y[i], s.logits(model, i))[metric] for part, i in rows.items()}
            tried.append({'lr': lr, **row})
            s.state['n_evaluations'] += 1                         # each candidate is one look at the guard part
            if sign * row['guard'] > sign * best:                 # false for nan
                best, kept = row['guard'], {n: p.detach().cpu().clone() for n, p in named.items()}
            _restore(named, start)
    finally:
        _restore(named, start)
        for p, flag in flags:
            p.requires_grad_(flag)
            p.grad = None
    s.state['n_finetunes'] = k = s.state.get('n_finetunes', 0) + 1
    s._write_state()
    info = {'metric': metric, 'epochs': epochs, 'guard_before': before, 'tried': tried}
    if kept is None:
        return [], {**info, 'result': 'No learning rate improves %s on guard. Nothing was changed.' % metric}
    return _as_edits(s, start, kept, k), {**info, 'result': 'The best candidate is pending. Use evaluate, then commit '
                                                           'or rollback.'}


@torch.no_grad()
def _restore(named, values):
    for n, p in named.items():
        p.copy_(values[n])


def _as_edits(s, start, trained, k):
    """One file and one edit for each parameter that changed, so the session can replay the result."""
    os.makedirs(s._p(FOLDER), exist_ok=True)
    edits = []
    for n, w in trained.items():
        if not torch.equal(w, start[n]):
            f = '%s/%d_%d.pt' % (FOLDER, k, len(edits))
            torch.save(w, s._p(f))
            edits.append({'op': 'trained', 'name': n, 'file': f})
    return edits
