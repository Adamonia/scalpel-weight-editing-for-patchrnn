"""Study 21 (pilot). python run21.py <part 1|2> <models> ; run in the working folder of study 20 (hold/, t_*/, comp/); written samples in ../r9/w/. Answers -> ../r9/out/<model>_<condition>.npy, settings -> .json"""
import sys, os, json, pickle, time, copy, numpy as np, pandas as pd, torch, comp20 as Q; from comp20 import *
from transformers import AutoTokenizer; from cases20 import pq
R9 = '../r9/'; OUT = R9 + 'out/'; os.makedirs(OUT, exist_ok=True); os.makedirs(R9 + 'cache', exist_ok=True); NAME = {k: v['name'] for k, v in json.load(open('meta.json')).items()}
def draw(j): r = np.random.default_rng([21, j]); return r.permutation(300)[:30], 300 + r.permutation(300)[:30]
def states(M, m, k, X, n, tag):
    f = R9 + 'cache/%s_%s.pt' % (k, tag)
    if not os.path.exists(f): torch.save([h.half() for h in hidden(M, m, X, n)], f)
    return [h.float() for h in torch.load(f)]
def train(M, m, H, y, i, n, lr, bs, ep=10):
    torch.manual_seed(20); r = np.random.default_rng(20); w = copy.deepcopy(m); i = np.asarray(i); ps = [p for a, p in w.named_parameters() if a.startswith(('out.', 'pre.')) or a.startswith('layers.') and int(a.split('.')[1]) >= n]; [p.requires_grad_(True) for p in ps]; op = torch.optim.AdamW(ps, lr=lr, weight_decay=.01)
    for e in range(ep):
        o = i[r.permutation(len(i))]
        for a in range(0, len(o), bs):
            with torch.enable_grad(): l = F.cross_entropy(head(M, w, upper(M, w, H, o[a:a + bs], n)), torch.tensor(y[o[a:a + bs]])); op.zero_grad(); l.backward(); op.step()
    return w
def main(part, k):
    d = pickle.load(open('hold/%s.pkl' % k, 'rb')); X, y = list(d['x']), np.asarray(d['y']).astype(int); N = len(X); M = mod(k); Q.SRC = open('t_%s/model.py' % k).read(); m = M.load(); n = len(m.layers) - 4; tk = AutoTokenizer.from_pretrained(NAME[k]); t0 = time.time()
    H = states(M, m, k, X, n, 'x'); S = states(M, m, k, [tuple(tk(s, truncation=True, max_length=128)['input_ids']) for s in pq('sst2').sentence], n, 'sst2') if k == 'm2' else None
    L0 = pickle.load(open('comp/%s.pkl' % k, 'rb')); base = L0['logits']['before']; ok = lambda L, i: float((L[:len(i)].argmax(1) == y[i]).mean())
    def save(c, w, info): np.save(OUT + '%s_%s.npy' % (k, c), predict(M, w, H[:N], n)); S and np.save(OUT + '%s_%s_sst2.npy' % (k, c), predict(M, w, S, n)); json.dump(info, open(OUT + '%s_%s.json' % (k, c), 'w')); print(k, c, info, round(time.time() - t0), 's', flush=True)
    def select(c, i, g, bs, H, y):
        b0 = float((base[g].argmax(1) == y[g]).mean()); best = (-1,); tried = []
        for lr in (3e-5, 1e-4, 3e-4): w = train(M, m, H, y, i, n, lr, bs); a = ok(predict(M, w, [H[j] for j in g], n), g); tried.append((lr, a)); best = (a, lr, w) if a > best[0] else best
        save(c, best[2] if best[0] >= b0 else m, dict(before=b0, tried=tried, kept=best[0] < b0))
    if part == '1':
        if k == 'm2' and not os.path.exists(OUT + 'm2_before_sst2.npy'): np.save(OUT + 'm2_before_sst2.npy', predict(M, m, S, n))
        f = F.relu if 'F.relu(s.pre' in Q.SRC else torch.tanh; A = np.concatenate([f(m.pre(upper(M, m, H, list(range(a, min(a + 25, N))), n))).detach().numpy() for a in range(0, N, 25)])
        for j in (1, 2, 3):
            i, g = draw(j); best = (-1,)
            for C in (.001, .01, .1, 1.): q = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(A[i], y[i]); P = np.full((N, base.shape[1]), -1e9); P[:, q.classes_] = q.predict_log_proba(A); a = float((P[g].argmax(1) == y[g]).mean()); best = (a, C, P) if a > best[0] else best
            b0 = float((base[g].argmax(1) == y[g]).mean()); np.save(OUT + '%s_new%d.npy' % (k, j), best[2] if best[0] >= b0 else base)
            if not os.path.exists(OUT + '%s_ft%d.json' % (k, j)): select('ft%d' % j, i, g, 8, H, y)
    else:
        i, g = draw(1); T = L0['info']['tried']; lr = max((t for t in T if t[0] == 'last four layers'), key=lambda t: t[3])[1]; W = json.load(open(R9 + 'map.json')); names = json.load(open(R9 + 'names.json'))[k]
        for c in ('d', 'n'):
            s = json.load(open(R9 + 'w/%s/samples.json' % W['%s_%s' % (k, c)])); s = [(t, names.index(v)) for t, v in s if v in names]; XW = [tuple(tk(*(t if isinstance(t, list) else [t]), truncation=True, max_length=128)['input_ids']) for t, _ in s]; HH = H + hidden(M, m, XW, n); yy = np.concatenate([y, [v for _, v in s]]); own = list(range(N, N + len(s)))
            if not os.path.exists(OUT + '%s_%s30.json' % (k, c)): select(c + '30', list(i) + own, g, 32, HH, yy)
            if not os.path.exists(OUT + '%s_%s300.json' % (k, c)): save(c + '300', train(M, m, HH, yy, list(range(300)) + own, n, lr, 32), dict(lr=lr, own=len(own)))
if __name__ == '__main__': [main(sys.argv[1], k) for k in sys.argv[2:]]
