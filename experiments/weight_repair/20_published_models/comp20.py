"""Study 20: methods that are compared with the agents. Selection on guard accuracy. The holdout answers are written to a file and not printed."""
import sys, os, pickle, json, time, copy, resource, importlib.util, numpy as np, torch
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
F = torch.nn.functional
def mod(k):
    s = importlib.util.spec_from_file_location('mod_' + k, 't_%s/model.py' % k); M = importlib.util.module_from_spec(s); s.loader.exec_module(M); torch.set_num_threads(2); return M
def bias(L, y):
    """Shift of the class outputs until the mean predicted probability of each class equals its share in the labels."""
    L = torch.tensor(L); K = L.shape[1]; q = torch.tensor(np.bincount(y, minlength=K) + 1e-3 * (np.bincount(y, minlength=K) == 0)).float(); q /= q.sum(); b = torch.zeros(K)
    for _ in range(3000): b += .5 * (q.log() - (L + b).softmax(1).mean(0).log())
    return (b - b.mean()).numpy()
def hidden(M, m, X, n):
    """States before the last four layers, one entry for each text."""
    H = []
    with torch.no_grad():
        for x in X:
            t = torch.tensor([x]); h = m.norm(m.word(t) + m.pos.weight[:t.shape[1]]); mk = t != M.PAD
            for l in m.layers[:n]: h = l(h, mk[:, None, None])
            H.append(h[0])
    return H
def upper(M, m, H, idx, n):
    T = max(len(H[i]) for i in idx); h = torch.zeros(len(idx), T, 768); mk = torch.zeros(len(idx), T, dtype=torch.bool)
    for a, i in enumerate(idx): h[a, :len(H[i])] = H[i]; mk[a, :len(H[i])] = True
    for l in m.layers[n:]: h = l(h, mk[:, None, None])
    return h[:, 0]
def head(M, m, z): return M.classes(m.out((F.relu if 'F.relu(s.pre' in SRC else torch.tanh)(m.pre(z))))
def predict(M, m, H, n):
    o = np.argsort([len(h) for h in H]); P = [None] * len(H)
    with torch.no_grad():
        for a in range(0, len(o), 25):
            for i, r in zip(o[a:a + 25], head(M, m, upper(M, m, H, o[a:a + 25], n))): P[i] = r.numpy()
    return np.stack(P)
for k in (sys.argv[1:] if __name__ == "__main__" else []):
    if os.path.exists('comp/%s.pkl' % k): continue
    os.makedirs('comp', exist_ok=True); d = pickle.load(open('hold/%s.pkl' % k, 'rb')); X, y = d['x'], d['y']; M = mod(k); SRC = open('t_%s/model.py' % k).read(); m = M.load(); n = len(m.layers) - 4; t0, c0 = time.time(), time.process_time(); R = {}
    H = hidden(M, m, X, n); L0 = predict(M, m, H, n); R['before'] = L0; g = slice(300, 600); acc = lambda L: float((L[g].argmax(1) == y[g]).mean())
    b = bias(L0[:300], y[:300]); R['bias'] = L0 + b; info = {'before': acc(L0), 'bias': acc(L0 + b)}
    with torch.no_grad(): Z = torch.cat([upper(M, m, H, list(range(a, min(a + 25, len(H)))), n) for a in range(0, len(H), 25)]); A = (F.relu if 'F.relu(s.pre' in SRC else torch.tanh)(m.pre(Z)).numpy()
    best = (-1,)
    for C in (.001, .01, .1, 1.):
        q = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(A[:300], y[:300]); P = np.full((len(y), int(y.max()) + 1), -1e9); P[:, q.classes_] = q.predict_log_proba(A); a = float((P[g].argmax(1) == y[g]).mean())
        if a > best[0]: best = (a, C, P)
    R['newlast'] = best[2]; info['newlast'] = best[:2]; best = (-1,); t1, c1 = time.time(), time.process_time(); tried = []
    for part, lrs, ep in (('last four layers', (3e-5, 1e-4, 3e-4), 10), ('output layer', (1e-3, 3e-3, 1e-2), 30)):
        for lr in lrs:
            torch.manual_seed(20); r = np.random.default_rng(20); w = copy.deepcopy(m); ps = [p for nme, p in w.named_parameters() if (nme.startswith('out.') if part == 'output layer' else nme.startswith(('out.', 'pre.')) or nme.startswith('layers.') and int(nme.split('.')[1]) >= n)]; [p.requires_grad_(True) for p in ps]; op = torch.optim.AdamW(ps, lr=lr, weight_decay=.01)
            for e in range(ep):
                o = r.permutation(300)
                for a in range(0, 300, 32):
                    i = o[a:a + 32]
                    with torch.enable_grad(): l = F.cross_entropy(head(M, w, Z[torch.tensor(i)] if part == 'output layer' else upper(M, w, H, i, n)), torch.tensor(y[i])); op.zero_grad(); l.backward(); op.step()
            P = predict(M, w, H[:600], n); a = float((P[g].argmax(1) == y[g]).mean()); tried.append((part, lr, ep, round(100 * a, 1)))
            if a > best[0]: best = (a, (part, lr, ep), w)
    info['finetune'] = best[:2]; info['tried'] = tried; info['finetune_seconds'] = round(time.time() - t1, 1); info['finetune_cpu'] = round(time.process_time() - c1, 1); info['peak_GB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); R['finetune'] = predict(M, best[2], H, n)
    pickle.dump(dict(logits=R, info=info), open('comp/%s.pkl' % k, 'wb')); print(k, json.dumps(info), flush=True)
