"""Command line.

  scalpel init  --run RUN --task TASK.py [--guard-metric NAME] [--split 0.3 0.2] [--seed 0] [--device cpu]
                [--batch-size 64] [--max-commits N] [--online] [--allow-finetune]
  scalpel tools
  scalpel call  --run RUN TOOL ['{"json": "arguments"}']
  scalpel agent --run RUN [--llm MODEL_ID] [--max-turns N]
  scalpel run   [--allow-host HOST[:PORT]] -- COMMAND ...
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog='scalpel', description='Weight-Space Programming of trained PyTorch models: '
                                 'an LLM agent or a person edits the weights directly, with a guard and a sealed holdout.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('init', help='Create a session for one model and one dataset.')
    p.add_argument('--run', required=True, help='New folder for the session.')
    p.add_argument('--task', required=True, help='Task file (see scalpel/task.py and examples/).')
    p.add_argument('--guard-metric', default=None,
                   help='Classes and labels: mcc (default), acc, macro_f1; classes also f1; labels also micro_f1. '
                        'Numbers: r2 (default), mae, rmse. Or a name from extra_metrics() of the task.')
    p.add_argument('--split', type=float, nargs=2, default=None, metavar=('DIAG', 'GUARD'),
                   help='Shares of diag and guard (default 0.3 0.2); the rest is the holdout. '
                        'Ignored if the task gives "part".')
    p.add_argument('--seed', type=int, default=None, help='Seed of the split (default 0).')
    p.add_argument('--device', default=None, help='Default: cuda if available, else cpu.')
    p.add_argument('--batch-size', type=int, default=None, help='Default 64.')
    p.add_argument('--max-commits', type=int, default=None, help='Limit of commits in the session (default: none).')
    p.add_argument('--online', action='store_true',
                   help='Allow internet access. Default: offline, so only a program without internet can call '
                        "the tools (see 'scalpel run').")
    p.add_argument('--allow-finetune', action='store_true',
                   help='Allow gradient training with the tool finetune. Default: not allowed, only direct edits.')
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
    p = sub.add_parser('run', help='Run a program, for example an agent, without internet (Linux or WSL2).')
    p.add_argument('--allow-host', action='append', default=[], metavar='HOST[:PORT]',
                   help='The only host that the program can reach, for example the API of the agent. Can be repeated.')
    p.add_argument('command', nargs=argparse.REMAINDER, help='-- and the command.')
    a = ap.parse_args(argv)

    if a.cmd == 'tools':
        from .tools import TOOLS, usage
        for t in TOOLS:
            print('%s\n    args: %s\n    %s' % (t['name'], usage(t), t['description']))
        return 0
    from .errors import ScalpelError
    from .session import Session
    try:
        if a.cmd == 'init':
            s = Session.create(a.run, a.task, guard_metric=a.guard_metric, split=a.split, seed=a.seed,
                               device=a.device, batch_size=a.batch_size, max_commits=a.max_commits,
                               offline=not a.online, allow_finetune=a.allow_finetune)
            print(json.dumps({'run': a.run, 'offline': s.cfg['offline'],
                              'allow_finetune': s.cfg['allow_finetune'], 'kind': s.goal.kind, 'n': s.n, 'classes': s.k,
                              'guard_rule': s.cfg['guard_rule'], 'parts': s.part_sizes(), 'diag': s.metrics_of('original', 'diag'),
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
        if a.cmd == 'run':
            cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
            if not cmd:
                ap.error('scalpel run needs a command.')
            from .offline import run
            r = run(cmd, a.allow_host)
            if r['blocked']:
                print('scalpel run: refused hosts: %s' % ', '.join(r['blocked']), file=sys.stderr)
            return r['returncode']
        if a.cmd == 'agent':
            from .agent import run_agent
            run_agent(a.run, llm=a.llm, max_turns=a.max_turns)
            return 0
    except ScalpelError as exc:
        print(json.dumps({'error': str(exc)}))
        return 2
    except Exception as exc:                         # task file or model errors: one JSON line, no traceback
        print(json.dumps({'error': '%s: %s' % (type(exc).__name__, exc)}))
        return 2
    return 1


if __name__ == '__main__':
    sys.exit(main())
