"""Test of the API agent loop with a scripted client: no network, no API key. Run: python tests/test_agent_loop.py"""
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, 'examples', 'tiny_text')

from scalpel import Session  # noqa: E402
from scalpel.agent import run_agent  # noqa: E402


def tool(i, name, args):
    return NS(stop_reason='tool_use', content=[NS(type='text', text='step %d' % i),
                                               NS(type='tool_use', id='toolu_%d' % i, name=name, input=args)])


SCRIPT = [
    tool(1, 'overview', {}),
    tool(2, 'row_stats', {'name': 'embed.weight'}),
    tool(3, 'edit_rows', {'name': 'embed.weight', 'mode': 'zero', 'select': {'count_max': 0}}),
    tool(4, 'evaluate', {}),
    tool(5, 'commit', {'rationale': 'rows that training never changed are random', 'error_type': 'untrained rows'}),
    tool(6, 'finalize', {'note': 'scripted test'}),
    NS(stop_reason='end_turn', content=[NS(type='text', text='Report: one edit.')]),
]


class Client:
    def __init__(self):
        self.i = 0
        self.messages = self

    def create(self, **kw):
        assert {t['name'] for t in kw['tools']} >= {'overview', 'commit', 'finalize'}
        r = SCRIPT[self.i]
        self.i += 1
        return r


def main():
    if not os.path.exists(os.path.join(EX, 'model.pt')):
        subprocess.check_call([sys.executable, os.path.join(EX, 'train.py')])
    run = os.path.join(tempfile.mkdtemp(prefix='scalpel_agent_'), 'run')
    Session.create(run, os.path.join(EX, 'task.py'))
    s = run_agent(run, llm='scripted', client=Client(), verbose=False)
    assert s.state['locked'] and s.state['n_commits'] == 1
    assert os.path.exists(os.path.join(run, 'transcript.jsonl'))
    print('AGENT LOOP TEST PASSED (%d scripted turns)' % len(SCRIPT))


if __name__ == '__main__':
    main()
