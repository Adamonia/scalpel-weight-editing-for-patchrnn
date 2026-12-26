"""Tests of the session rules with the example task.

Run: python tests/test_session.py [--device cuda]   (about 30 seconds on a CPU)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, 'examples', 'tiny_text')
TASK = os.path.join(EX, 'task.py')
DEVICE = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'

from scalpel import Session, ScalpelError, dispatch  # noqa: E402
from scalpel.session import HOLDOUT  # noqa: E402
from scalpel.tools import api_tools  # noqa: E402


def ok(n, msg):
    print('ok %d: %s' % (n, msg))


def main():
    if not os.path.exists(os.path.join(EX, 'model.pt')):
        subprocess.check_call([sys.executable, os.path.join(EX, 'train.py')])
    run = os.path.join(tempfile.mkdtemp(prefix='scalpel_test_'), 'run')
    s = Session.create(run, TASK, guard_metric='mcc', device=DEVICE, offline=False)
    print('device: %s' % s.device)
    w_orig = {k: v.detach().cpu().clone() for k, v in s.model.state_dict().items()}

    # 1. Parts are disjoint and cover all rows; the holdout cannot be read.
    d, g = s.rows('diag'), s.rows('guard')
    assert len(set(d) & set(g)) == 0 and len(d) + len(g) + (s.part == HOLDOUT).sum() == s.n
    sizes = s.part_sizes()
    for part in ('diag', 'guard', 'holdout'):            # stratified: same class shares in every part
        share = sizes[part]['per_class'][1] / sizes[part]['n']
        assert abs(share - s.y.mean()) < 0.01, (part, share)
    try:
        s.rows('holdout')
        raise AssertionError('holdout rows were readable')
    except ScalpelError:
        pass
    assert 'error' in dispatch(s, 'show_sample', {'id': int(g[0])})
    ok(1, 'parts are disjoint; holdout and guard samples are not readable')

    # 2. An edit is pending until commit; evaluate does not change the committed weights.
    assert dispatch(s, 'edit_tensor', {'name': 'head.bias', 'value': 5.0, 'mode': 'add', 'index': [1]})['pending_edits'] == 1
    ev = dispatch(s, 'evaluate')
    assert ev['diag']['after']['mcc'] < ev['diag']['before']['mcc']
    ok(2, 'pending edit is evaluated on diag and guard')

    # 3. A harmful commit is refused; rollback removes it.
    assert 'Commit refused' in dispatch(s, 'commit', {'rationale': 'test'})['error']
    assert dispatch(s, 'rollback')['pending_edits_removed'] == 1
    ok(3, 'harmful commit is refused, rollback works')

    # 4. A helpful edit is committed; the state survives a reload of the session.
    dispatch(s, 'edit_rows', {'name': 'embed.weight', 'mode': 'zero', 'select': {'count_max': 0}})
    c = dispatch(s, 'commit', {'rationale': 'untrained rows'})
    assert c.get('commit') == 1, c
    s2 = Session(run)
    assert s2.state['committed'] == s.state['committed']
    assert s2.metrics_of('committed', 'diag') == s.metrics_of('committed', 'diag')
    w = s2.committed().embed.weight.detach().cpu().numpy()
    counts = np.load(os.path.join(EX, 'data.npz'))['counts']
    assert np.all(w[counts == 0] == 0) and np.all(np.linalg.norm(w[counts > 0], axis=1) > 0)
    ok(4, 'commit works and the state replays after a reload')

    # 5. Other edits and instruments run.
    for name, args in [('edit_lowrank', {'name': 'head.weight', 'rank': 1}),
                       ('edit_rows', {'name': 'embed.weight', 'mode': 'shrink', 'value': 3}),
                       ('edit_rows', {'name': 'embed.weight', 'mode': 'mean', 'select': {'ids': [1500, 1501]}}),
                       ('edit_tensor', {'name': 'encoder.linear1.weight', 'value': 0.5, 'mode': 'scale',
                                        'index': [{'range': [0, 8]}, None]})]:
        r = dispatch(s, name, args)
        assert 'error' not in r, (name, r)
        if args.get('select', {}).get('ids') == [1500, 1501]:
            assert s._undo[-1][2].shape[0] == 2          # undo keeps the two changed rows only
    dispatch(s, 'rollback')
    s.model_with([])
    assert all(torch.equal(v.detach().cpu(), w_orig[k]) for k, v in s.model.state_dict().items())
    s.working()
    assert len(os.listdir(os.path.join(run, 'cache'))) <= 6
    for name, args in [('overview', {}), ('metrics', {'part': 'guard'}), ('per_class', {}), ('list_errors', {'limit': 3}),
                       ('show_sample', {'id': int(d[0])}), ('weight_read', {'name': 'head.bias'}), ('weight_stats', {}),
                       ('row_stats', {'name': 'embed.weight'}), ('activation_stats', {'module': 'encoder.linear1'}),
                       ('logit_shift_scan', {})]:
        r = dispatch(s, name, args)
        assert 'error' not in r, (name, r)
    json.dumps(r)
    ok(5, 'all edits and instruments run; undo gives the exact original weights; old cache files are removed')

    # 6. finalize reads the holdout once and locks the session.
    # 6. Bad calls return an error, are journaled, and do not stop the session.
    n_before = sum(1 for _ in open(os.path.join(run, 'journal.jsonl'), encoding='utf-8'))
    for name, args in [('weight_read', {'name': 'no_such_parameter'}),
                       ('edit_rows', {'name': 'embed.weight', 'mode': 'scale'}),
                       ('edit_tensor', {'name': 'head.bias', 'value': 1.0, 'index': [99]}),
                       ('edit_tensor', {'name': 'head.bias', 'value': 1.0, 'index': [0, 0]}),
                       ('weight_read', {'nme': 'head.bias'}),
                       ('no_such_tool', {})]:
        r = dispatch(s, name, args)
        assert 'error' in r, (name, r)
    assert sum(1 for _ in open(os.path.join(run, 'journal.jsonl'), encoding='utf-8')) == n_before + 6
    assert s.state['pending'] == [] and 'error' not in dispatch(s, 'evaluate')
    ok(6, 'bad calls give an error, are journaled, and the session goes on')

    f = dispatch(s, 'finalize')
    assert f['holdout']['after']['acc'] > f['holdout']['before']['acc']
    assert 'error' in dispatch(s, 'edit_tensor', {'name': 'head.bias', 'value': 0.0})
    assert 'error' in dispatch(s, 'finalize')
    for fn in ('FINAL.json', 'final_predictions.npz', 'edited_model.pt', 'journal.jsonl'):
        assert os.path.exists(os.path.join(run, fn)), fn
    ok(7, 'finalize writes the result files and locks the session')
    custom_guard_and_init()
    print('ALL TESTS PASSED')


CUSTOM = '''
import os, sys
EX = %r
sys.path.insert(0, EX)
import task as base


def _in_ex(fn):
    cwd = os.getcwd()
    os.chdir(EX)
    try:
        return fn()
    finally:
        os.chdir(cwd)


def load_model():
    return _in_ex(base.load_model)


def load_data():
    return _in_ex(base.load_data)

def extra_metrics(y, logits):
    pred = logits.argmax(1)
    return {'recall_class_0': 100.0 * float((pred[y == 0] == 0).mean())}

def guard(part, before, after):
    if after['recall_class_0'] < before['recall_class_0'] - 1:
        return False, 'recall of class 0 falls'
    return True
'''


def custom_guard_and_init():
    tmp = tempfile.mkdtemp(prefix='scalpel_custom_')
    # 8. A failed init leaves no session folder behind, and a second init works.
    run = os.path.join(tmp, 'run')
    r = subprocess.run([sys.executable, '-m', 'scalpel', 'init', '--run', run, '--task', os.path.join(tmp, 'missing.py')],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and json.loads(r.stdout)['error'] and not os.path.exists(run), r.stdout + r.stderr
    try:
        Session.create(run, TASK, guard_metric='no_such_metric')
        raise AssertionError('unknown guard metric was accepted')
    except ScalpelError:
        pass
    assert not os.path.exists(run)
    ok(8, 'a failed init writes nothing')

    # 9. The task guard() replaces the default rule; extra metrics are reported and usable as guard metric.
    with open(os.path.join(tmp, 'task_custom.py'), 'w', encoding='utf-8') as fp:
        fp.write(CUSTOM % EX)
    s = Session.create(run, os.path.join(tmp, 'task_custom.py'), guard_metric='recall_class_0', device=DEVICE,
                       offline=False)
    assert s.cfg['guard_rule'] == 'task guard()' and 'recall_class_0' in s.metrics_of('original', 'diag')
    dispatch(s, 'edit_tensor', {'name': 'head.bias', 'value': 3.0, 'mode': 'add', 'index': [1]})
    r = dispatch(s, 'commit', {'rationale': 'push to class 1'})
    assert 'recall of class 0 falls' in r.get('error', ''), r
    dispatch(s, 'rollback')
    f = dispatch(s, 'finalize')
    assert 'recall_class_0' in f['holdout']['after'] and f['guard_rule'] == 'task guard()'
    ok(9, 'custom guard and extra metrics work')

    # 10. A session refuses to open if load_model() now gives other weights.
    with open(os.path.join(tmp, 'task_custom.py'), 'a', encoding='utf-8') as fp:
        fp.write('\n_lm = load_model\n\ndef load_model():\n    m = _lm()\n    m.head.bias.data += 1\n    return m\n')
    try:
        Session(run)
        raise AssertionError('changed weights were not found')
    except ScalpelError:
        pass
    ok(10, 'changed weights of the task are found')

    # 11. The tool schemas are valid JSON Schema (strict validators of other agent APIs need this).
    try:
        import jsonschema
    except ImportError:
        print('skip 11: jsonschema is not installed')
        return
    for t in api_tools():
        jsonschema.Draft202012Validator.check_schema(t['input_schema'])
    ok(11, 'all tool schemas are valid JSON Schema')


if __name__ == '__main__':
    main()
