"""Command line.

  scalpel init  --run RUN --task TASK.py [--guard-metric mcc|f1|acc|macro_f1] [--split 0.3 0.2] [--seed 0]
  scalpel tools
  scalpel call  --run RUN TOOL ['{"json": "arguments"}']
  scalpel agent --run RUN [--llm MODEL_ID] [--max-turns N]
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog='scalpel', description='Weight-Space Programming of trained classifiers: '
                                 'an LLM agent or a person edits the weights directly, with a guard and a sealed holdout.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('init', help='Create a session for one model and one dataset.')
    p.add_argument('--run', required=True, help='New folder for the session.')
    p.add_argument('--task', required=True, help='Task file (see scalpel/task.py and examples/).')
    p.add_argument('--guard-metric', default='mcc', choices=['mcc', 'f1', 'acc', 'macro_f1'])
    p.add_argument('--split', type=float, nargs=2, default=[0.3, 0.2], metavar=('DIAG', 'GUARD'),
                   help='Shares of diag and guard; the rest is the holdout. Ignored if the task gives "part".')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default=None)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-commits', type=int, default=None)
    sub.add_parser('tools', help='List the tools.')
    p = sub.add_parser('call', help='Call one tool.')
    p.add_argument('--run', required=True)
    p.add_argument('--actor', default='operator', help='Name written to the journal (for example the agent name).')
    p.add_argument('tool')
    p.add_argument('args', nargs='?', default='{}', help='JSON arguments.')
    p = sub.add_parser('agent', help='Run the Claude API agent loop (needs ANTHROPIC_API_KEY).')
    p.add_argument('--run', required=True)
    p.add_argument('--llm', default=None)
    p.add_argument('--max-turns', type=int, default=60)
    a = ap.parse_args(argv)

    if a.cmd == 'tools':
        from .tools import TOOLS
        for t in TOOLS:
            print('%-18s %s' % (t['name'], t['description']))
        return 0
    from .session import Session, ScalpelError
    from .task import TaskError
    try:
        if a.cmd == 'init':
            s = Session.create(a.run, a.task, guard_metric=a.guard_metric, split=tuple(a.split), seed=a.seed,
                               device=a.device, batch_size=a.batch_size, max_commits=a.max_commits)
            print(json.dumps({'run': a.run, 'n': s.n, 'classes': s.k, 'diag': s.metrics_of('original', 'diag'),
                              'guard': s.metrics_of('original', 'guard')}))
            return 0
        if a.cmd == 'call':
            from .tools import dispatch
            try:
                args = json.loads(a.args)
            except json.JSONDecodeError as exc:
                print(json.dumps({'error': 'The arguments are not valid JSON: %s' % exc}))
                return 2
            print(json.dumps(dispatch(Session(a.run), a.tool, args, actor=a.actor), ensure_ascii=False, default=str))
            return 0
        if a.cmd == 'agent':
            from .agent import run_agent
            run_agent(a.run, llm=a.llm, max_turns=a.max_turns)
            return 0
    except (ScalpelError, TaskError) as exc:
        print(json.dumps({'error': str(exc)}))
        return 2
    return 1


if __name__ == '__main__':
    sys.exit(main())
