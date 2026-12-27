"""Study 20, description that was not planned: fine-tuning and the new output layer of model m2 (best setting of comp20.py, trained again) on the SST-2 validation part. python extra20b.py <sst2 parquet file> -> extra20b.txt"""
import sys, pickle, copy, numpy as np, pandas as pd, torch, comp20 as Q; from comp20 import *
from math import comb; from transformers import AutoTokenizer
k = 'm2'; s = pd.read_parquet(sys.argv[1]); t = AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); S = [tuple(t(a, truncation=True, max_length=128)['input_ids']) for a in s.sentence]; ys = s.label.to_numpy()
d = pickle.load(open('hold/m2.pkl', 'rb')); X, y = d['x'][:600], d['y'][:600]; c = pickle.load(open('comp/m2.pkl', 'rb')); M = mod(k); Q.SRC = open('t_m2/model.py').read(); m = M.load(); n = len(m.layers) - 4; H = hidden(M, m, X, n); HS = hidden(M, m, S, n); R = {'before': predict(M, m, HS, n)}
f = F.relu if 'F.relu(s.pre' in Q.SRC else torch.tanh; st = lambda H: np.concatenate([f(m.pre(upper(M, m, H, list(range(a, min(a + 25, len(H)))), n))).detach().numpy() for a in range(0, len(H), 25)])
with torch.no_grad(): A, AS = st(H), st(HS)
q = make_pipeline(StandardScaler(), LogisticRegression(C=c['info']['newlast'][1], max_iter=5000)).fit(A[:300], y[:300]); R['new output layer'] = q.predict_log_proba(AS); print('same guard accuracy as in comp20:', (q.predict(A[300:600]) == y[300:600]).mean(), c['info']['newlast'])
part, lr, ep = c['info']['finetune'][1]; torch.manual_seed(20); r = np.random.default_rng(20); w = copy.deepcopy(m); ps = [p for a, p in w.named_parameters() if a.startswith(('out.', 'pre.')) or a.startswith('layers.') and int(a.split('.')[1]) >= n]; [p.requires_grad_(True) for p in ps]; op = torch.optim.AdamW(ps, lr=lr, weight_decay=.01)
for e in range(ep):
    o = r.permutation(300)
    for a in range(0, 300, 32):
        i = o[a:a + 32]
        with torch.enable_grad(): l = F.cross_entropy(head(M, w, upper(M, w, H, i, n)), torch.tensor(y[i])); op.zero_grad(); l.backward(); op.step()
print('same guard accuracy as in comp20:', (predict(M, w, H, n)[300:600].argmax(1) == y[300:600]).mean(), c['info']['finetune']); R['fine-tuning'] = predict(M, w, HS, n)
def p(a, b): n, k = int((a & ~b).sum()), int((~a & b).sum()); s = n + k; return 1. if s == 0 else min(1., 2 * sum(comb(s, i) for i in range(min(n, k) + 1)) / 2 ** s)
neg = s.sentence.str.contains(r"\b(?:not|n't|no|never|nobody|nothing|none|neither|nor|without|hardly)\b", regex=True).to_numpy() | s.sentence.str.contains("n't").to_numpy(); b = R['before'].argmax(1) == ys
o = '\n'.join('SST-2 validation, %s, %s: %.1f, p against before %.3f' % (j, w, 100 * (v.argmax(1) == ys)[i].mean(), p((v.argmax(1) == ys)[i], b[i])) for j, v in R.items() for w, i in (('all 872', np.ones(len(ys), bool)), ('200 with a negation word', neg), ('672 without', ~neg)))
open('extra20b.txt', 'w').write(o + '\n'); print(o)
