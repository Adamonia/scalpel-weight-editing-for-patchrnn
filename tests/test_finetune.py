"""Tests of the fine-tuning setting: forbidden by default, allowed with --allow-finetune.
Run: python tests/test_finetune.py [--device cuda]   (about 40 seconds on a CPU)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, 'examples', 'tiny_text')
TASK = os.path.join(EX, 'task.py')
DEVICE = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
TMP = tempfile.mkdtemp(prefix='scalpel_training_')

from scalpel import Session, ScalpelError, dispatch  # noqa: E402
from scalpel.agent import NO_TRAINING, SYSTEM_PROMPT, TRAINING, run_agent  # noqa: E402
from scalpel.tools import api_tools  # noqa: E402

HEAD = '''
import numpy as np
import torch
from torch import nn

N = 900
R = np.random.default_rng(0)
X = R.normal(size=(N, 8)).astype('float32')


def net(outputs, damage=1):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, outputs)).eval()
    with torch.no_grad():
        m[0].weight[:, 0] *= damage
    return m


@torch.no_grad()
def teacher(outputs):
    return net(outputs)(torch.tensor(X)).numpy()


'''
KINDS = {
    'class, one output': "def load_model(): return net(1, 6)\n"
                         "def load_data(): return {'inputs': X, 'y': (teacher(1)[:, 0] > np.median(teacher(1))).astype(int)}\n",
    'labels': "def load_model(): return net(4, 6)\n"
              "def load_data(): return {'inputs': X, 'y': (teacher(4) > 0).astype(int)}\n",
    'number': "def load_model(): return net(3, 6)\ndef load_data(): return {'inputs': X, 'y': teacher(3)}\n",
    'score': "def load_model(): return net(2, 6)\ndef load_data(): return {'inputs': X, 'y': teacher(2)}\n"
             "def score(y, out): return -((out - torch.as_tensor(y, device=out.device)) ** 2).mean(1)\n",
}


def session(name, task=TASK, allow_finetune=True, **kw):
    return Session.create(os.path.join(TMP, name.replace(' ', '_')), task, device=DEVICE, offline=False,
                          allow_finetune=allow_finetune, **kw)


def kind(name, code):
    path = os.path.join(TMP, 'task_%s.py' % name.replace(' ', '_').replace(',', ''))
    with open(path, 'w', encoding='utf-8') as fp:
        fp.write(HEAD + code)
    return path


def weights(s):
    return {k: v.detach().cpu().clone() for k, v in s.model.state_dict().items()}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def cli(*args):
    p = subprocess.run([sys.executable, '-m', 'scalpel', *args], cwd=ROOT, capture_output=True, text=True)
    return json.loads(p.stdout.splitlines()[-1])


def not_allowed():
    """1. Default: no training, not by the tool, not by an edit that names a file, not in the agent loop."""
    run = os.path.join(TMP, 'default')
    assert cli('init', '--run', run, '--task', TASK, '--device', DEVICE, '--online')['allow_finetune'] is False
    assert 'not allowed' in cli('call', '--run', run, 'finetune')['error']
    s = Session(run)
    w = weights(s)
    assert 'not allowed' in dispatch(s, 'finetune')['error']
    torch.save(torch.zeros(2), os.path.join(run, 'mine.pt'))
    r = dispatch(s, 'edit_layers', {'edits': [{'op': 'trained', 'name': 'head.bias', 'file': 'mine.pt'}]})
    assert 'Only finetune' in r['error'], r
    dispatch(s, 'edit_layers', {'edits': [{'op': 'tensor', 'name': 'head.bias', 'value': 1, 'file': 'config.json'}]})
    dispatch(s, 'rollback')                                       # removes only files that finetune made
    assert os.path.exists(s._p('config.json')) and os.path.exists(s._p('mine.pt'))
    s.working()
    assert same(w, weights(s)) and s.state['pending'] == [] and not os.path.exists(s._p('trained'))
    assert dispatch(s, 'overview')['allow_finetune'] is False
    assert 'finetune' not in {t['name'] for t in api_tools()}
    f = dispatch(s, 'finalize')
    assert f['allow_finetune'] is False and f['n_finetunes'] == 0
    print('ok 1: training is not allowed by default')


def allowed():
    """2. Allowed: the result is pending, can be rolled back exactly, replays after a reload, and is recorded."""
    run = os.path.join(TMP, 'allowed')
    assert cli('init', '--run', run, '--task', TASK, '--device', DEVICE, '--online', '--allow-finetune')['allow_finetune'] is True
    s = Session(run)
    w, flags = weights(s), [p.requires_grad for p in s.model.parameters()]
    dispatch(s, 'edit_tensor', {'name': 'head.bias', 'value': 0.1, 'mode': 'add', 'index': [1]})
    r = dispatch(s, 'finetune', {'lrs': [1e-3], 'epochs': 2, 'name_filter': 'head'})
    assert [e.get('op') for e in s.state['pending']] == ['tensor', 'trained', 'trained'], r      # head.weight, head.bias
    assert dispatch(s, 'rollback')['pending_edits_removed'] == 3 and os.listdir(s._p('trained')) == []
    s.working()
    assert same(w, weights(s)) and flags == [p.requires_grad for p in s.model.parameters()]
    assert all(p.grad is None for p in s.model.parameters())
    r = dispatch(s, 'finetune')
    assert [t['lr'] for t in r['tried']] == [1e-5, 1e-4, 1e-3] and r['pending_edits'] == len(w), r
    best = max(t['guard'] for t in r['tried'])
    ev = dispatch(s, 'evaluate')['guard']
    assert ev['after']['mcc'] == best > ev['before']['mcc'] == r['guard_before']
    assert dispatch(s, 'commit', {'rationale': 'training'})['commit'] == 1
    moved = os.path.join(TMP, 'moved')
    shutil.copytree(run, moved)                                   # the paths of the files are relative to the folder
    s2 = Session(moved)
    assert s2.logits(s2.committed(), s2.rows('guard')).tolist() == s.logits(s.committed(), s.rows('guard')).tolist()
    f = dispatch(s2, 'finalize')
    assert f['allow_finetune'] is True and f['n_finetunes'] == 2 and len(f['weight_diff']) == len(w)
    assert f['holdout']['after']['mcc'] > f['holdout']['before']['mcc']
    saved = torch.load(os.path.join(moved, 'edited_model.pt'), weights_only=True)
    s.committed()
    assert same(weights(s), saved) and not same(w, saved)
    assert 'locked' in dispatch(s2, 'finetune')['error']
    print('ok 2: training gives pending edits: rollback, commit, reload and the final test work')


def no_gain():
    """3. A result that is not better on guard, and bad arguments, change nothing."""
    s = session('no_gain')
    w = weights(s)
    r = dispatch(s, 'finetune', {'lrs': [50.0], 'epochs': 1})
    assert 'Nothing was changed' in r['result'] and s.state['pending'] == [], r
    for args in [{'lrs': [-1]}, {'epochs': 0}, {'name_filter': 'no such name'}]:
        assert 'error' in dispatch(s, 'finetune', args), args
    assert same(w, weights(s)) and s.state['n_finetunes'] == 1
    print('ok 3: no gain on guard: nothing is changed')


def data_protocol():
    """4. The gradient uses diag samples only."""
    s = session('protocol')
    seen, batch = [], s.task.batch

    def spy(idx):
        if torch.is_grad_enabled():
            seen.extend(np.asarray(idx).tolist())
        return batch(idx)
    s.task.batch = spy
    dispatch(s, 'finetune', {'lrs': [1e-4], 'epochs': 2})
    assert sorted(set(seen)) == sorted(s.rows('diag').tolist()) and len(seen) == 2 * len(s.rows('diag'))
    print('ok 4: training reads the diag part only')


def all_kinds():
    for name, code in KINDS.items():
        s = session('kind ' + name, kind(name, code))
        r = dispatch(s, 'finetune', {'lrs': [1e-3, 1e-2], 'epochs': 20})
        assert r.get('pending_edits'), (name, r)
        assert dispatch(s, 'commit', {'rationale': 'training'}).get('commit') == 1, name
        h = dispatch(s, 'finalize')['holdout']
        assert h['after'][s.cfg['guard_metric']] > h['before'][s.cfg['guard_metric']], (name, h)
    s = session('mae', kind('mae', KINDS['number']), guard_metric='mae')
    r = dispatch(s, 'finetune', {'lrs': [1e-2], 'epochs': 20})
    assert r['tried'][0]['guard'] < r['guard_before'] and r['pending_edits']               # lower is better
    s = session('hard', kind('hard', KINDS['score'].replace('-((out', '-((out.detach()')))
    assert 'needs a gradient' in dispatch(s, 'finetune')['error'] and s.state['pending'] == []
    s = session('lstm', kind('lstm', '''
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.l, self.o, self.scale = nn.LSTM(1, 8, batch_first=True), nn.Linear(8, 2), nn.Parameter(torch.tensor(1.0))
    def forward(self, x): return self.scale * self.o(self.l(x[..., None])[0][:, -1])


def load_model(): return Net().eval()
def load_data(): return {'inputs': X, 'y': (X[:, -1] > 0).astype(int)}
'''))
    r = dispatch(s, 'finetune', {'lrs': [1e-2], 'epochs': 5})
    assert r.get('pending_edits') == len(list(s.model.parameters())), r
    dispatch(s, 'rollback')
    assert s.working().scale.item() == 1.0
    if torch.backends.quantized.supported_engines and DEVICE == 'cpu':
        import warnings
        warnings.filterwarnings('ignore')
        s = session('int8', kind('int8', KINDS['labels'].replace(
            'return net(4, 6)', 'return torch.ao.quantization.quantize_dynamic(net(4, 6), {nn.Linear}, dtype=torch.qint8)')))
        assert 'int8 model cannot be trained' in dispatch(s, 'finetune')['error']
    print('ok 5: classes, labels, numbers, scores and recurrent models can be trained; int8 models are refused')


def agent_loop():
    """6. The prompt and the tools of the built-in loop follow the setting."""
    assert SYSTEM_PROMPT.count(NO_TRAINING) == 1
    for allowed in (False, True):
        seen = {}

        def create(**kw):
            seen.update(kw)
            return NS(stop_reason='refusal', content=[])
        s = session('loop_%s' % allowed, allow_finetune=allowed)
        run_agent(s.dir, llm='scripted', client=NS(messages=NS(create=create)), verbose=False)
        assert ('finetune' in {t['name'] for t in seen['tools']}) is allowed
        assert (TRAINING in seen['system'], NO_TRAINING in seen['system']) == (allowed, not allowed)
    print('ok 6: the agent loop offers training only if it is allowed')


def main():
    if not os.path.exists(os.path.join(EX, 'model.pt')):
        subprocess.check_call([sys.executable, os.path.join(EX, 'train.py')])
    not_allowed()
    allowed()
    no_gain()
    data_protocol()
    all_kinds()
    agent_loop()
    print('ALL TESTS PASSED')


if __name__ == '__main__':
    main()
