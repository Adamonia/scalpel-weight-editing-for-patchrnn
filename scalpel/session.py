"""A session: one model, one run folder. The data protocol is enforced here.

Run folder:
  config.json       task file, split, guard rule, limits
  state.json        committed edits, pending edits, counters, locked flag
  journal.jsonl     every tool call with its arguments and result
  cache/            logits of diag and guard for each edit list (can be deleted at any time)
  FINAL.json        holdout result (written by finalize; the session is then locked)
  final_predictions.npz, edited_model.pt
"""
import copy
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

from . import edits as E
from .errors import ScalpelError
from .metrics import METRICS, bootstrap_delta, mcnemar, metrics
from .task import load_task

DIAG, GUARD, HOLDOUT = 0, 1, 2
PART_NAMES = {'diag': DIAG, 'guard': GUARD}
DEFAULTS = {'guard_metric': 'mcc', 'split': (0.3, 0.2), 'seed': 0, 'batch_size': 64, 'max_commits': None}

__all__ = ['Session', 'ScalpelError', 'DIAG', 'GUARD', 'HOLDOUT', 'DEFAULTS']


def stratified_split(y, fractions, seed):
    """Split each class in the same shares, so every part holds every class."""
    rng = np.random.default_rng(seed)
    part = np.full(len(y), HOLDOUT, dtype=np.int8)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        a = int(round(fractions[0] * len(idx)))
        b = a + int(round(fractions[1] * len(idx)))
        part[idx[:a]] = DIAG
        part[idx[a:b]] = GUARD
    return part


def edits_key(edit_list):
    return hashlib.sha1(json.dumps(edit_list, sort_keys=True).encode()).hexdigest()[:16]


class Session:
    @staticmethod
    def create(run_dir, task_path, guard_metric=None, split=None, seed=None, device=None,
               batch_size=None, max_commits=None):
        """Load and check everything first; write the run folder only if all checks pass."""
        if os.path.exists(os.path.join(run_dir, 'config.json')):
            raise ScalpelError('A session exists in %s. Use a new folder.' % run_dir)
        cfg = {'task': os.path.abspath(task_path),
               'guard_metric': guard_metric or DEFAULTS['guard_metric'],
               'split': list(split or DEFAULTS['split']),
               'seed': DEFAULTS['seed'] if seed is None else seed,
               'device': device or ('cuda' if torch.cuda.is_available() else 'cpu'),
               'batch_size': batch_size or DEFAULTS['batch_size'],
               'max_commits': max_commits, 'created': time.time()}
        if sum(cfg['split']) >= 1 or min(cfg['split']) <= 0:
            raise ScalpelError('split gives the shares of diag and guard; both > 0 and their sum < 1.')
        s = Session(run_dir, cfg=cfg)                 # loads the task, model and data; nothing written yet
        probe = s.rows('diag')[:256]
        names = set(s.score(s.y[probe], s.logits(s.original, probe)))
        if cfg['guard_metric'] not in names:
            raise ScalpelError('guard_metric must be one of %s.' % sorted(names))
        cfg['guard_rule'] = 'task guard()' if s.task.custom_guard else 'metric %s must not fall' % cfg['guard_metric']
        made = not os.path.exists(run_dir)
        try:
            os.makedirs(run_dir, exist_ok=True)
            s._write_state()
            s.log('session_created', {'task': cfg['task'], 'n': s.n, 'classes': s.k, 'parts': s.part_sizes(),
                                      'guard_rule': cfg['guard_rule']})
            with open(s._p('config.json'), 'w') as fp:       # written last: its presence marks a valid session
                json.dump(cfg, fp, indent=1)
        except Exception:
            if made:
                shutil.rmtree(run_dir, ignore_errors=True)
            raise
        return s

    def __init__(self, run_dir, cfg=None):
        self.dir = run_dir
        if cfg is None:
            if not os.path.exists(self._p('config.json')):
                raise ScalpelError('No session in %s. Run scalpel init first.' % run_dir)
            with open(self._p('config.json')) as fp:
                cfg = json.load(fp)
        self.cfg = cfg
        self.task = load_task(cfg['task'])
        d = self.task.data
        self.y = d['y']
        self.n = len(self.y)
        self.k = int(len(d.get('class_names', [])) or self.y.max() + 1)
        self.part = np.asarray(d['part'], dtype=np.int8) if 'part' in d else \
            stratified_split(self.y, cfg['split'], cfg['seed'])
        if len(self.part) != self.n:
            raise ScalpelError("'part' and 'y' have a different number of rows.")
        self.device = torch.device(cfg['device'])
        self.original = self.task.model().to(self.device)
        self.original_state = {k: v.detach().cpu().clone() for k, v in self.original.state_dict().items()}
        self.state = {'committed': [], 'pending': [], 'n_commits': 0, 'n_evaluations': 0, 'locked': False}
        if os.path.exists(self._p('state.json')):
            with open(self._p('state.json')) as fp:
                self.state = json.load(fp)
        self._model, self._model_key = None, None

    # ---------- files
    def _p(self, name):
        return os.path.join(self.dir, name)

    def _write_state(self):
        with open(self._p('state.json'), 'w') as fp:
            json.dump(self.state, fp, indent=1)

    def log(self, kind, payload):
        with open(self._p('journal.jsonl'), 'a', encoding='utf-8') as fp:
            fp.write(json.dumps({'t': round(time.time(), 2), 'kind': kind, **payload}, default=str) + '\n')

    def check_open(self):
        if self.state.get('locked'):
            raise ScalpelError('The session is finalized and locked. Start a new session.')

    # ---------- data
    def rows(self, part):
        if part not in PART_NAMES:
            raise ScalpelError('part must be diag or guard. The holdout is sealed until finalize.')
        return np.where(self.part == PART_NAMES[part])[0]

    def part_sizes(self):
        return {name: {'n': int((self.part == v).sum()),
                       'per_class': np.bincount(self.y[self.part == v], minlength=self.k).tolist()}
                for name, v in (('diag', DIAG), ('guard', GUARD), ('holdout', HOLDOUT))}

    def counts_of(self, name):
        return self.task.data['counts'].get(name)

    def score(self, y, logits):
        """All metrics of one set of logits, with the extra metrics of the task."""
        return {**metrics(y, logits.argmax(1), self.k), **self.task.extra_metrics(y, logits)}

    # ---------- models
    def edits(self, which):
        return {'original': [], 'committed': self.state['committed'],
                'working': self.state['committed'] + self.state['pending']}[which]

    def model_with(self, edit_list):
        key = edits_key(edit_list)
        if key != self._model_key:
            self._model, self._model_key = None, None          # free the old copy first
            m = copy.deepcopy(self.original)
            for e in edit_list:
                E.apply(m, e, self.counts_of)
            self._model, self._model_key = m.eval(), key
        return self._model

    def working(self):
        return self.model_with(self.edits('working'))

    def committed(self):
        return self.model_with(self.edits('committed'))

    @torch.no_grad()
    def logits(self, model, idx):
        out = []
        bs = self.cfg['batch_size']
        for a in range(0, len(idx), bs):
            batch = _to(self.task.batch(idx[a:a + bs]), self.device)
            out.append(self.task.forward(model, batch).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.k))

    def cached_logits(self, which, part):
        """Logits of 'original', 'committed' or 'working' weights on diag or guard, cached on disk."""
        edit_list = self.edits(which)
        path = self._p(os.path.join('cache', '%s_%s.npy' % (part, edits_key(edit_list))))
        if os.path.exists(path):
            return np.load(path)
        lg = self.logits(self.model_with(edit_list), self.rows(part))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, lg)
        return lg

    def metrics_of(self, which, part):
        return self.score(self.y[self.rows(part)], self.cached_logits(which, part))

    # ---------- edits and control
    def add_edit(self, edit):
        """Apply the edit to the working model in place; it stays pending until commit or rollback."""
        self.check_open()
        m = self.working()
        try:
            info = E.apply(m, edit, self.counts_of)
        except Exception:
            self._model, self._model_key = None, None          # the copy may be half changed: rebuild it
            raise
        self.state['pending'].append(edit)
        self._model_key = edits_key(self.edits('working'))
        self._write_state()
        return {'pending_edits': len(self.state['pending']), **info}

    def evaluate(self):
        self.check_open()
        out = {}
        for part in ('diag', 'guard'):
            y = self.y[self.rows(part)]
            la, lb = self.cached_logits('committed', part), self.cached_logits('working', part)
            a, b = la.argmax(1), lb.argmax(1)
            out[part] = {'before': self.score(y, la), 'after': self.score(y, lb),
                         'n_fixed': int(((a != y) & (b == y)).sum()), 'n_broken': int(((a == y) & (b != y)).sum())}
        self.state['n_evaluations'] += 1
        self._write_state()
        return out

    def guard_check(self, ev):
        """Default rule: the guard metric must not fall on diag or guard. A task guard() replaces it."""
        custom = self.task.custom_guard
        for part in ('diag', 'guard'):
            before, after = ev[part]['before'], ev[part]['after']
            if custom:
                r = self.task._in_dir(custom, part, before, after)
                ok, why = (r if isinstance(r, tuple) else (bool(r), ''))
                if not ok:
                    return 'Commit refused by the task guard on %s%s.' % (part, ': ' + why if why else '')
            else:
                g = self.cfg['guard_metric']
                if after[g] < before[g]:
                    return 'Commit refused: %s on %s falls from %s to %s. Roll back or change the edit.' \
                        % (g, part, before[g], after[g])
        return None

    def commit(self, rationale, error_type=''):
        self.check_open()
        if not self.state['pending']:
            raise ScalpelError('No pending edits.')
        mc = self.cfg.get('max_commits')
        if mc and self.state['n_commits'] >= mc:
            raise ScalpelError('The limit of %d commits is reached.' % mc)
        ev = self.evaluate()
        refused = self.guard_check(ev)
        if refused:
            raise ScalpelError(refused)
        self.state['committed'] += self.state['pending']
        self.state['pending'] = []
        self.state['n_commits'] += 1
        self._write_state()
        return {'commit': self.state['n_commits'], 'rationale': rationale, 'error_type': error_type, **ev}

    def rollback(self):
        self.check_open()
        n = len(self.state['pending'])
        self.state['pending'] = []
        self._write_state()
        return {'pending_edits_removed': n}

    def finalize(self, note='', n_boot=10000):
        self.check_open()
        if self.state['pending']:
            raise ScalpelError('Commit or roll back the pending edits first.')
        idx = np.where(self.part == HOLDOUT)[0]
        y = self.y[idx]
        b_lg = self.logits(self.committed(), idx)
        a_lg = self.logits(self.original, idx)
        a, b = a_lg.argmax(1), b_lg.argmax(1)
        tested = [m for m in dict.fromkeys([self.cfg['guard_metric'], 'acc', 'f1']) if m in METRICS]
        res = {'note': note, 'n_commits': self.state['n_commits'], 'edits': self.state['committed'],
               'guard_rule': self.cfg.get('guard_rule'),
               'holdout': {'before': self.score(y, a_lg), 'after': self.score(y, b_lg),
                           'mcnemar': mcnemar(y, a, b),
                           'bootstrap': {m: bootstrap_delta(y, a, b, self.k, m, n_boot=n_boot) for m in tested}},
               'weight_diff': self.weight_diff()}
        with open(self._p('FINAL.json'), 'w') as fp:
            json.dump(res, fp, indent=1)
        np.savez_compressed(self._p('final_predictions.npz'), ids=idx, y=y, logits_original=a_lg, logits_edited=b_lg)
        torch.save(self.committed().state_dict(), self._p('edited_model.pt'))
        self.state['locked'] = True
        self._write_state()
        return res

    def weight_diff(self):
        out = []
        cur = self.committed().state_dict()
        for name, w0 in self.original_state.items():
            if not torch.is_floating_point(w0):
                continue
            d = cur[name].detach().float().cpu() - w0.float()
            n = int((d != 0).sum())
            if n:
                out.append({'name': name, 'elements_changed': n, 'share_changed_pct': round(100 * n / d.numel(), 3),
                            'l2_change': round(float(d.norm()), 6),
                            'relative_l2_pct': round(100 * float(d.norm()) / max(float(w0.float().norm()), 1e-12), 3)})
        return out


def _to(batch, device):
    """Move tensors to the device; leave text and other objects as they are."""
    if isinstance(batch, dict):
        return {k: _to(v, device) for k, v in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return batch
