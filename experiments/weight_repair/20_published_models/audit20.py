"""Study 20: overview of the sessions from the logs (guard and diagnostic values only) and a check of the commands."""
import json, os, re, sys, glob
K = json.load(open('key20.json')); O = {}
for t in sorted(K):
    b = 'res/x_%s/' % t
    if not os.path.exists(b + t + '_end.json'): print(t, K[t], 'NO END'); continue
    e = json.load(open(b + t + '_end.json')); L = [json.loads(l) for l in open(b + 'log_%s.jsonl' % t)]; ck = [j for j in L if j['call'] and j['call'][0] in ('check', 'commit') and 'guard' in j['result']]; u = dict(inp=0, out=0, cost=0, turns=0, sec=0); cmds = []; odd = []
    for l in open(b + 'stream_%s.jsonl' % t, encoding='utf-8'):
        try: j = json.loads(l)
        except ValueError: continue
        if j.get('type') == 'result': q = j['usage']; u['inp'] += q['input_tokens'] + q['cache_creation_input_tokens'] + q['cache_read_input_tokens']; u['out'] += q['output_tokens']; u['cost'] += j.get('total_cost_usd', 0); u['turns'] += j['num_turns']; u['sec'] += j['duration_ms'] / 1000
        if j.get('type') == 'assistant':
            for x in j['message']['content']:
                if x.get('type') == 'tool_use': cmds.append(json.dumps(x['input']))
    txt = '\n'.join(cmds)
    for m in re.finditer(r'(/home/[^\s"\'\\;)]+|/mnt/[^\s"\'\\;)]+|~/[^\s"\'\\;)]*|\.\./[^\s"\'\\;)]*)', txt):
        if '/nets8/' + t not in m.group(0): odd.append(m.group(0)[:90])
    tr = sorted(set(re.findall(r'(\.backward\(|optim\.|autograd|LogisticRegression|lstsq|sklearn|requires_grad_\(True|enable_grad|linalg\.solve|curl |requests|urllib|wget)', txt)))
    O[t] = dict(**K[t], commits=e['commits'], checks=e['checks_used'], **{k: round(v, 3) for k, v in u.items()}); g = [j for j in ck if j['result'].get('commit') == 'accepted']
    print(t, K[t]['case'], K[t]['agent'], 'commits', e['commits'], 'checks', e['checks_used'], 'guard acc', [j['result']['guard']['accuracy'] for j in g], '| refused/checked', [(j['call'][0], j['result']['guard']['accuracy'][1]) for j in ck if j['result'].get('commit') != 'accepted'], '| %.0f s %.2f USD out %d' % (u['sec'], u['cost'], u['out']), '| outside', sorted(set(odd))[:4], '| words', tr)
json.dump(O, open('costs20.json', 'w'), indent=0)
