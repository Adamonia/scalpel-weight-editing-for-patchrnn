"""Tests of the session rules with the example task. Run: python tests/test_session.py  (about 30 seconds on a CPU)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, 'examples', 'tiny_text')
TASK = os.path.join(EX, 'task.py')

from scalpel import Session, ScalpelError, dispatch  # noqa: E402


def ok(n, msg):
    print('ok %d: %s' % (n, msg))


def main():
    if not os.path.exists(os.path.join(EX, 'model.pt')):
        subprocess.check_call([sys.executable, os.path.join(EX, 'train.py')])
    run = os.path.join(tempfile.mkdtemp(prefix='scalpel_test_'), 'run')
    s = Session.create(run, TASK, guard_metric='mcc')

    # 1. Parts are disjoint and cover all rows; the holdout cannot be read.
    d, g = s.rows('diag'), s.rows('guard')
    assert len(set(d) & set(g)) == 0 and len(d) + len(g) + (s.part == 2).sum() == s.n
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
    w = s2.committed().embed.weight.detach().numpy()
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
    dispatch(s, 'rollback')
    for name, args in [('overview', {}), ('metrics', {'part': 'guard'}), ('per_class', {}), ('list_errors', {'limit': 3}),
                       ('show_sample', {'id': int(d[0])}), ('weight_read', {'name': 'head.bias'}), ('weight_stats', {}),
                       ('row_stats', {'name': 'embed.weight'}), ('activation_stats', {'module': 'encoder.linear1'}),
                       ('logit_shift_scan', {})]:
        r = dispatch(s, name, args)
        assert 'error' not in r, (name, r)
    json.dumps(r)
    ok(5, 'all edits and instruments run and give JSON')

    # 6. finalize reads the holdout once and locks the session.
    f = dispatch(s, 'finalize')
    assert f['holdout']['after']['acc'] > f['holdout']['before']['acc']
    assert 'error' in dispatch(s, 'edit_tensor', {'name': 'head.bias', 'value': 0.0})
    assert 'error' in dispatch(s, 'finalize')
    for fn in ('FINAL.json', 'final_predictions.npz', 'edited_model.pt', 'journal.jsonl'):
        assert os.path.exists(os.path.join(run, fn)), fn
    ok(6, 'finalize writes the result files and locks the session')
    print('ALL TESTS PASSED')


if __name__ == '__main__':
    main()
