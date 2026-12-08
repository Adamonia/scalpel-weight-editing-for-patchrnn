"""A session: one model, one run folder. The data protocol is enforced here.

Run folder:
  config.json       task file, split, guard metric, limits
  state.json        committed edits, pending edits, counters, locked flag
  journal.jsonl     every tool call with its arguments and result
  FINAL.json        holdout result (written by finalize; the session is then locked)
  final_predictions.npz, edited_model.pt
"""
import copy
import hashlib
import json
import os
import time

import numpy as np
import torch

from . import edits as E
from .metrics import METRICS, bootstrap_delta, mcnemar, metrics
from .task import load_task

DIAG, GUARD, HOLDOUT = 0, 1, 2
PART_NAMES = {'diag': DIAG, 'guard': GUARD}


class ScalpelError(Exception):
    pass


def _split(n, fractions, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    a = int(round(fractions[0] * n))
    b = a + int(round(fractions[1] * n))
    part = np.full(n, HOLDOUT, dtype=np.int8)
    part[perm[:a]] = DIAG
    part[perm[a:b]] = GUARD
    return part


class Session:
    @staticmethod
    def create(run_dir, task_path, guard_metric='mcc', split=(0.3, 0.2), seed=0, device=None,
               batch_size=64, max_commits=None):
        if os.path.exists(os.path.join(run_dir, 'config.json')):
            raise ScalpelError('A session exists in %s. Use a new folder.' % run_dir)
        if guard_metric not in METRICS:
            raise ScalpelError('guard_metric must be one of %s.' % (METRICS,))
        os.makedirs(run_dir, exist_ok=True)
        cfg = {'task': os.path.abspath(task_path), 'guard_metric': guard_metric, 'split': list(split),
               'seed': seed, 'device': device or ('cuda' if torch.cuda.is_available() else 'cpu'),
               'batch_size': batch_size, 'max_commits': max_commits, 'created': time.time()}
        with open(os.path.join(run_dir, 'config.json'), 'w') as fp:
            json.dump(cfg, fp, indent=1)
        s = Session(run_dir)
        s._write_state()
        s.log('session_created', {'task': cfg['task'], 'n': s.n, 'classes': s.k,
                                  'parts': {p: int((s.part == v).sum()) for p, v in
                                            (('diag', DIAG), ('guard', GUARD), ('holdout', HOLDOUT))}})
        return s

    def __init__(self, run_dir):
        self.dir = run_dir
        with open(self._p('config.json')) as fp:
            self.cfg = json.load(fp)
        self.task = load_task(self.cfg['task'])
        d = self.task.data
        self.y = d['y']
        self.n = len(self.y)
        self.k = int(len(d.get('class_names', [])) or self.y.max() + 1)
        self.part = np.asarray(d['part'], dtype=np.int8) if 'part' in d else \
            _split(self.n, self.cfg['split'], self.cfg['seed'])
        self.device = torch.device(self.cfg['device'])
        self.original = self.task.model().to(self.device)
        self.original_state = copy.deepcopy(self.original.state_dict())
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

    def counts_of(self, name):
        return self.task.data['counts'].get(name)

    # ---------- models
    def model_with(self, edit_list):
        key = hashlib.sha1(json.dumps(edit_list, sort_keys=True).encode()).hexdigest()
        if key != self._model_key:
            m = copy.deepcopy(self.original)
            for e in edit_list:
                E.apply(m, e, self.counts_of)
            self._model, self._model_key = m.eval(), key
        return self._model

    def working(self):
        return self.model_with(self.state['committed'] + self.state['pending'])

    def committed(self):
        return self.model_with(self.state['committed'])

    @torch.no_grad()
    def logits(self, model, idx):
        out = []
        bs = self.cfg['batch_size']
        for a in range(0, len(idx), bs):
            batch = self.task.batch(idx[a:a + bs])
            batch = {k: v.to(self.device) for k, v in batch.items()} if isinstance(batch, dict) else batch.to(self.device)
            out.append(self.task.forward(model, batch).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.k))

    def cached_logits(self, which, part):
        """Logits of 'original', 'committed' or 'working' weights on diag or guard, cached on disk."""
        edit_list = {'original': [], 'committed': self.state['committed'],
                     'working': self.state['committed'] + self.state['pending']}[which]
        key = hashlib.sha1(json.dumps(edit_list, sort_keys=True).encode()).hexdigest()[:16]
        path = self._p('cache_%s_%s.npy' % (part, key))
        if os.path.exists(path):
            return np.load(path)
        lg = self.logits(self.model_with(edit_list), self.rows(part))
        np.save(path, lg)
        return lg

    def metrics_of(self, which, part):
        lg = self.cached_logits(which, part)
        return metrics(self.y[self.rows(part)], lg.argmax(1), self.k)

    # ---------- edits and control
    def add_edit(self, edit):
        self.check_open()
        m = copy.deepcopy(self.working())
        try:
            info = E.apply(m, edit, self.counts_of)
        except E.EditError as exc:
            raise ScalpelError(str(exc))
        self.state['pending'].append(edit)
        self._write_state()
        return {'pending_edits': len(self.state['pending']), **info}

    def evaluate(self):
        self.check_open()
        self.state['n_evaluations'] += 1
        self._write_state()
        out = {}
        for part in ('diag', 'guard'):
            y = self.y[self.rows(part)]
            a = self.cached_logits('committed', part).argmax(1)
            b = self.cached_logits('working', part).argmax(1)
            out[part] = {'before': metrics(y, a, self.k), 'after': metrics(y, b, self.k),
                         'n_fixed': int(((a != y) & (b == y)).sum()), 'n_broken': int(((a == y) & (b != y)).sum())}
        return out

    def commit(self, rationale, error_type=''):
        self.check_open()
        if not self.state['pending']:
            raise ScalpelError('No pending edits.')
        mc = self.cfg.get('max_commits')
        if mc and self.state['n_commits'] >= mc:
            raise ScalpelError('The limit of %d commits is reached.' % mc)
        ev = self.evaluate()
        g = self.cfg['guard_metric']
        for part in ('diag', 'guard'):
            if ev[part]['after'][g] < ev[part]['before'][g]:
                raise ScalpelError('Commit refused: %s on %s falls from %s to %s. Roll back or change the edit.'
                                   % (g, part, ev[part]['before'][g], ev[part]['after'][g]))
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

    def finalize(self, note=''):
        self.check_open()
        if self.state['pending']:
            raise ScalpelError('Commit or roll back the pending edits first.')
        idx = np.where(self.part == HOLDOUT)[0]
        y = self.y[idx]
        a_lg = self.logits(self.original, idx)
        b_lg = self.logits(self.committed(), idx)
        a, b = a_lg.argmax(1), b_lg.argmax(1)
        g = self.cfg['guard_metric']
        res = {'note': note, 'n_commits': self.state['n_commits'], 'edits': self.state['committed'],
               'holdout': {'before': metrics(y, a, self.k), 'after': metrics(y, b, self.k),
                           'mcnemar': mcnemar(y, a, b),
                           'bootstrap': {m: bootstrap_delta(y, a, b, self.k, m) for m in sorted({g, 'acc', 'f1'})}},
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
            d = (cur[name].float() - w0.float())
            n = int((d != 0).sum())
            if n:
                out.append({'name': name, 'elements_changed': n, 'share_changed_pct': round(100 * n / d.numel(), 3),
                            'l2_change': round(float(d.norm()), 6),
                            'relative_l2_pct': round(100 * float(d.norm()) / max(float(w0.float().norm()), 1e-12), 3)})
        return out
