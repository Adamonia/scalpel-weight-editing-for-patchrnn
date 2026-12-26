"""Tests of the kinds of tasks with planted defects: one output for two classes, regression, several labels, own score
(text generation, segmentation) and int8 models. Run: python tests/test_kinds.py   (about 40 seconds)

In each case the labels come from a teacher model, and the tested model is the teacher with one damaged weight.
The right repair is thus known: undo the damage.
"""
import os
import sys
import tempfile
import textwrap
import warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')

from scalpel import Session, ScalpelError, dispatch  # noqa: E402

TMP = tempfile.mkdtemp(prefix='scalpel_kinds_')
HEAD = '''
import numpy as np
import torch
from torch import nn

N = 1500
R = np.random.default_rng(0)


def net(outputs):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, outputs)).eval()


def damaged(m):
    with torch.no_grad():
        m[0].weight[:, 0] *= 6
    return m


X = R.normal(size=(N, 8)).astype('float32')


@torch.no_grad()
def teacher(outputs):
    return net(outputs)(torch.tensor(X)).numpy()
'''
REPAIR = ('edit_tensor', {'name': '0.weight', 'mode': 'scale', 'value': 1 / 6, 'index': [None, 0]})
HARM = ('edit_tensor', {'name': '0.weight', 'mode': 'scale', 'value': 5.0, 'index': [None, 1]})


def task(name, code):
    path = os.path.join(TMP, name + '.py')
    with open(path, 'w', encoding='utf-8') as fp:
        fp.write(HEAD + textwrap.dedent(code))
    return path


def session(name, code, **kw):
    return Session.create(os.path.join(TMP, 'run_' + name), task(name, code), offline=False, device='cpu', **kw)


def refused(name, code, text, **kw):
    try:
        session(name, code, **kw)
    except ScalpelError as exc:
        assert text in str(exc), exc
        assert not os.path.exists(os.path.join(TMP, 'run_' + name))
        return
    raise AssertionError('%s was accepted' % name)


def full(s, metric, repair=REPAIR, harm=HARM, module='0'):
    """Instruments, refused harmful edit, accepted repair, reload, final test."""
    for tool, args in [('overview', {}), ('metrics', {'part': 'guard'}), ('list_errors', {'limit': 3}),
                       ('show_sample', {'id': int(s.rows('diag')[0])}), ('activation_stats', {'module': module})]:
        r = dispatch(s, tool, args)
        assert 'error' not in r, (tool, r)
    assert 'error' not in dispatch(s, *harm)
    assert 'Commit refused' in dispatch(s, 'commit', {'rationale': 'harm'}).get('error', ''), s.goal.kind
    dispatch(s, 'rollback')
    before = s.metrics_of('committed', 'guard')
    assert 'error' not in dispatch(s, *repair)
    r = dispatch(s, 'commit', {'rationale': 'repair'})
    assert r.get('commit') == 1, r
    s2 = Session(s.dir)
    assert s2.metrics_of('committed', 'guard') == s.metrics_of('committed', 'guard') != before
    f = dispatch(s2, 'finalize')
    assert 'error' not in f, f
    h = f['holdout']
    assert h['after'][metric] > h['before'][metric]
    return h


def one_output():
    code = '''
    def load_model(): return damaged(net(1))
    def load_data(): return {'inputs': X, 'y': (teacher(1)[:, 0] > 0).astype(int)}
    '''
    s = session('one', code)
    two = session('two', code + '''
    def forward(m, x):
        o = m(x)
        return torch.cat([0 * o, o], 1)
    ''')
    assert s.k == 2 and s.metrics_of('original', 'diag') == two.metrics_of('original', 'diag')
    i = s.rows('diag')
    out = s.task.model()(s.task.batch(i)).detach().numpy()[:, 0]
    assert abs(s.metrics_of('original', 'diag')['acc'] - 100 * ((out > 0) == s.y[i]).mean()) < 1e-3
    h = full(s, 'mcc')
    assert h['after']['acc'] == 100 and h['mcnemar']['p'] < 0.001
    refused('prob', code + '''
    def forward(m, x): return torch.sigmoid(m(x))
    ''', 'before the sigmoid')
    print('ok 1: two classes with one output: same results as with two outputs; probabilities are refused')


def regression():
    code = '''
    def load_model(): return damaged(net(%d))
    def load_data(): return {'inputs': X, 'y': teacher(%d)%s + R.normal(size=N%s) * 0.05}
    '''
    for name, args in [('reg1', (1, 1, '[:, 0]', '')), ('reg3', (3, 3, '', ' * 3).reshape(N, 3'))]:
        s = session(name, code % args)
        i = s.rows('guard')
        o, y = s.task.model()(s.task.batch(i)).detach().numpy().reshape(s.y[i].shape), s.y[i]
        m = s.metrics_of('original', 'guard')
        assert abs(m['mae'] - np.abs(o - y).mean()) < 1e-4 and abs(m['rmse'] - np.sqrt(((o - y) ** 2).mean())) < 1e-4
        assert abs(m['r2'] - (1 - ((o - y) ** 2).mean(0) / y.var(0)).mean()) < 1e-4
        h = full(s, 'r2')
        best = (1 - 0.05 ** 2 / s.y[s.part == 2].var(0)).mean()          # the noise in y is the limit
        assert abs(h['after']['r2'] - best) < 0.02 and h['bootstrap']['mae']['p_two_sided'] < 0.001, (h, best)
    s = session('reg_mae', code % (1, 1, '[:, 0]', ''), guard_metric='mae')
    assert s.cfg['guard_rule'] == 'metric mae must not rise'
    full(s, 'r2')
    refused('reg_metric', code % (1, 1, '[:, 0]', ''), 'guard_metric must be one of', guard_metric='mcc')
    refused('reg_shape', code % (2, 1, '[:, 0]', ''), 'one number for each value of y')
    print('ok 2: regression with one and with three outputs')


def several_labels():
    code = '''
    def load_model(): return damaged(net(4))
    def load_data(): return {'inputs': X, 'y': (teacher(4) > 0).astype(int)}
    '''
    s = session('labels', code)
    i = s.rows('guard')
    p, y = s.task.model()(s.task.batch(i)).detach().numpy() > 0, s.y[i] == 1
    m = s.metrics_of('original', 'guard')
    tp, fp, fn, tn = (p & y).sum(0), (p & ~y).sum(0), (~p & y).sum(0), (~p & ~y).sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0)
    a, b, c, d = (float(v.sum()) for v in (tp, fp, fn, tn))
    mcc = (a * d - b * c) / np.sqrt((a + b) * (a + c) * (d + b) * (d + c))
    assert abs(m['acc'] - 100 * (p == y).all(1).mean()) < 1e-3 and abs(m['macro_f1'] - 100 * f1.mean()) < 1e-3
    assert abs(m['mcc'] - mcc) < 1e-4 and abs(m['micro_f1'] - 200 * a / (2 * a + b + c)) < 1e-3
    assert 'error' not in dispatch(s, 'per_class') and 'error' not in dispatch(s, 'logit_shift_scan')
    h = full(s, 'mcc')
    assert h['after']['acc'] == 100 and h['mcnemar']['p'] < 0.001
    refused('onehot', '''
    def load_model(): return net(4)
    def load_data(): return {'inputs': X, 'y': np.eye(4, dtype=int)[np.arange(N) % 4]}
    ''', 'exactly one label')
    print('ok 3: several labels for each sample')


def own_score():
    # Text generation: score = mean log-likelihood of the next token.
    s = session('lm', '''
    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.e, self.o = nn.Embedding(30, 30), nn.Linear(30, 30)
        def forward(self, ids): return self.o(self.e(ids))

    def language_model():                   # token t is followed by t + 1 (modulo 30)
        m = LM()
        with torch.no_grad():
            m.e.weight.copy_(torch.eye(30)); m.o.bias.zero_()
            m.o.weight.copy_(6 * torch.eye(30).roll(1, 0))
        return m

    T = (R.integers(0, 30, (N, 1)) + np.arange(12)) %% 30

    def load_model():
        m = language_model()
        with torch.no_grad(): m.o.weight[:, :10] = 0       # the model forgot what follows the tokens 0 to 9
        return m
    def load_data(): return {'inputs': T, 'y': T}
    def score(y, logits):
        lp = logits[:, :-1].log_softmax(-1)
        return lp.gather(-1, torch.as_tensor(y[:, 1:])[..., None]).mean((1, 2))
    '''.replace('%%', '%'))
    fix = torch.zeros(30, 10)
    fix[range(1, 11), range(10)] = 6
    h = full(s, 'score', ('edit_tensor', {'name': 'o.weight', 'value': fix.tolist(), 'index': [None, {'range': [0, 10]}]}),
             ('edit_tensor', {'name': 'o.weight', 'value': 0.5, 'mode': 'scale'}), 'o')
    assert h['n_worse'] == 0 and h['bootstrap']['score']['p_two_sided'] < 0.001
    # Segmentation: score = share of right pixels.
    s = session('seg', '''
    I = R.normal(size=(N, 3, 8, 8)).astype('float32')
    def conv():
        torch.manual_seed(0)
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 2, 1)).eval()
    def load_model():
        m = conv()
        with torch.no_grad(): m[2].bias[1] += 0.25
        return m
    def load_data():
        with torch.no_grad(): return {'inputs': I, 'y': conv()(torch.tensor(I)).argmax(1).numpy()}
    def score(y, out): return (out.argmax(1) == torch.as_tensor(y)).float().mean((1, 2))
    ''')
    h = full(s, 'score', ('edit_tensor', {'name': '2.bias', 'value': -0.25, 'mode': 'add', 'index': [1]}),
             ('edit_tensor', {'name': '2.bias', 'value': 2, 'mode': 'add', 'index': [1]}))
    assert h['before']['score'] < 0.9 and h['after']['score'] == 1, h
    refused('no_score', '''
    def load_model(): return nn.Conv2d(3, 2, 1)
    def load_data(): return {'inputs': np.zeros((N, 3, 4, 4), 'float32'), 'y': np.arange(N) % 2}
    ''', 'define score(y, output)')
    print('ok 4: own score for text generation and segmentation')


def int8():
    dynamic = '''
    def quantized(m): return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, torch.qint8)
    def load_model(): return quantized(damaged(net(3)))
    def fresh(): return quantized(net(3))
    def load_data(): return {'inputs': X, 'y': teacher(3).argmax(1)}
    '''
    static = '''
    import torch.ao.quantization as Q
    I = R.normal(size=(N, 3, 8, 8)).astype('float32')
    def conv():
        torch.manual_seed(0)
        return nn.Sequential(Q.QuantStub(), nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(288, 3), Q.DeQuantStub()).eval()
    def quantized(m):
        m.qconfig = Q.get_default_qconfig('x86')
        p = Q.prepare(m)
        with torch.no_grad(): p(torch.tensor(I[:200]))
        return Q.convert(p)
    def load_model():
        m = conv()
        with torch.no_grad(): m[1].weight[:, 0] *= 6
        return quantized(m)
    def fresh(): return quantized(conv())
    def load_data():
        with torch.no_grad(): return {'inputs': I, 'y': conv()(torch.tensor(I)).argmax(1).numpy()}
    '''
    if 'x86' not in torch.backends.quantized.supported_engines:
        print('skip 5: this computer has no int8 engine for x86')
        return
    for name, code, layer, k in [('int8_dynamic', dynamic, '0', 1), ('int8_static', static, '1', 1)]:
        s = session(name, code)
        i = s.rows('diag')
        x = s.task.batch(i)
        plain = s.task.mod.load_model()                          # the int8 model of PyTorch, without Scalpel
        with torch.no_grad():
            assert torch.equal(plain(x), s.model(x))
        w0 = s.model.get_submodule(layer).weight.clone()
        index = [None, 0] + [None] * (w0.dim() - 2)
        repair = ('edit_tensor', {'name': layer + '.weight', 'mode': 'scale', 'value': 1 / 6, 'index': index})
        harm = ('edit_tensor', {'name': layer + '.weight', 'mode': 'scale', 'value': 0.0})
        dispatch(s, *repair)
        w = s.working().get_submodule(layer)
        q = w._layer[0].weight()
        assert q.is_quantized and torch.equal(q.dequantize(), w.weight)            # the edit is on the int8 steps
        dispatch(s, 'rollback')
        assert torch.equal(s.working().get_submodule(layer).weight, w0)            # undo is exact
        h = full(s, 'mcc', repair, harm, layer)
        assert h['mcnemar']['p'] < 0.001
        saved = torch.load(os.path.join(s.dir, 'edited_model.pt'), weights_only=False)
        m = s.task.mod.fresh()                                   # the saved file fits the original int8 model
        m.load_state_dict(saved)
        hold = np.where(s.part == 2)[0]
        with torch.no_grad():
            pred = torch.cat([m(s.task.batch(hold[a:a + 64])) for a in range(0, len(hold), 64)]).argmax(1).numpy()
        assert abs(100 * (pred == s.y[hold]).mean() - h['after']['acc']) < 1e-3
    refused('int8_lstm', '''
    def load_model(): return torch.ao.quantization.quantize_dynamic(nn.Sequential(nn.LSTM(8, 4)), {nn.LSTM}, torch.qint8)
    def load_data(): return {'inputs': X, 'y': np.arange(N) % 2}
    ''', 'cannot be edited')
    print('ok 5: int8 models, dynamic and static; int8 LSTM layers are refused')


if __name__ == '__main__':
    one_output()
    regression()
    several_labels()
    own_score()
    int8()
    print('ALL TESTS PASSED')
