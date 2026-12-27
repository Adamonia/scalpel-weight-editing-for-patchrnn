"""Study 20: tests P1 to P4 of the plan. python ana20.py -> results20.json, results20.txt"""
import json, pickle, itertools, numpy as np; from math import comb; from before20 import met
O = json.load(open('final20.json')); MM = ['m%d' % i for i in range(1, 9)]; AG = ['opus', 'sonnet', 'haiku']; D = {k: pickle.load(open('hold/%s.pkl' % k, 'rb')) for k in MM + ['h1', 'h2']}; C = {k: pickle.load(open('comp/%s.pkl' % k, 'rb')) for k in MM}
T = {(v['case'], v['agent']): t for t, v in O.items()}; h = slice(600, None)
def flip(d): d = np.array(d); s = np.array(list(itertools.product((1, -1), repeat=len(d)))); return float((abs((s * d).mean(1)) >= abs(d.mean()) - 1e-9).mean())
def ci(d):
    """All shifts that the sign-flip test does not refuse at 0.05."""
    d = np.array(d); g = np.linspace(d.min() - 5, d.max() + 5, 4001); ok = [x for x in g if flip(d - x) > .05]; return [round(min(ok), 1), round(max(ok), 1)]
def mcn(a, b): n = int((a & ~b).sum()); m = int((~a & b).sum()); k = n + m; return 1. if k == 0 else min(1., 2 * sum(comb(k, i) for i in range(min(n, m) + 1)) / 2 ** k)
def holm(p):
    p = np.array(p); o = np.argsort(p); q = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, (len(p) - i) * p[j]); q[j] = min(1, r)
    return q.tolist()
R = {}; A = {}
for k in MM + ['h1', 'h2']:
    y, f = D[k]['y'][h], D[k]['fault'][h]; S = dict(C[k]['logits']) if k in C else {}
    for a in AG: S[a] = np.load('pred/%s.npy' % T[k, a])
    if k not in C:
        from comp20 import mod
        M = mod(k); S['before'] = M.forward(M.load(), D[k]['x']).numpy()
    A[k] = {n: S[n][h].argmax(1) == y for n in S}; K = int(max(y.max() + 1, S['before'].shape[1]))
    R[k] = {n: dict(four=[round(float(v), 1) for v in met(y, S[n][h].argmax(1), K)], acc=round(100 * float(A[k][n].mean()), 2), fault=round(100 * float(A[k][n][f == 1].mean()), 1) if f.any() else None, normal=round(100 * float(A[k][n][f == 0].mean()), 1), p_before=mcn(A[k][n], A[k]['before'])) for n in S}
g = lambda n, r='before': [R[k][n]['acc'] - R[k][r]['acc'] for k in MM]; out = []; say = lambda *a: (print(*a), out.append(' '.join(map(str, a))))
q = holm([R[k][a]['p_before'] for a in AG for k in MM]); [R[k][a].update(p_holm=q[i * 8 + j]) for i, a in enumerate(AG) for j, k in enumerate(MM)]
for k in MM + ['h1', 'h2']: say(k, 'n', len(D[k]['y']) - 600, {n: (R[k][n]['acc'], R[k][n]['fault'], R[k][n]['normal']) for n in R[k]}, 'commits', {a: O[T[k, a]]['commits'] for a in AG}, 'p', {a: round(R[k][a].get('p_holm', R[k][a]['p_before']), 4) for a in AG}, 'four Opus', R[k]['before']['four'], R[k]['opus']['four'])
p = holm([flip(g(a)) for a in AG]); [say('P1', a, 'mean gain %.1f' % np.mean(g(a)), ci(g(a)), 'p', round(flip(g(a)), 4), 'Holm', round(p[i], 4)) for i, a in enumerate(AG)]
p = holm([flip(g('opus', a)) for a in AG[1:]]); [say('P2 Opus minus', a, '%.1f' % np.mean(g('opus', a)), ci(g('opus', a)), 'Holm', round(p[i], 4)) for i, a in enumerate(AG[1:])]
p = holm([flip(g('opus', a)) for a in ('finetune', 'newlast', 'bias')]); [say('P3 Opus minus', a, '%.1f' % np.mean(g('opus', a)), ci(g('opus', a)), 'Holm', round(p[i], 4), '| gain of the method %.1f' % np.mean(g(a))) for i, a in enumerate(('finetune', 'newlast', 'bias'))]
for a in AG + ['finetune', 'newlast', 'bias']: say(a, 'mean on fault samples %.1f' % np.mean([R[k][a]['fault'] - R[k]['before']['fault'] for k in MM if R[k][a]['fault'] is not None]), 'on normal samples (m2-m8) %.1f' % np.mean([R[k][a]['normal'] - R[k]['before']['normal'] for k in MM[1:]]), 'four metrics', np.round(np.mean([np.array(R[k][a]['four']) - R[k]['before']['four'] for k in MM], 0), 1).tolist())
json.dump(R, open('results20.json', 'w'), indent=1); open('results20.txt', 'w').write('\n'.join(out) + '\n')
