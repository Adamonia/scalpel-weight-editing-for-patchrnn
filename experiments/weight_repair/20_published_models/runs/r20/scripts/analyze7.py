import torch, numpy as np
from model import load, forward, diag
m = load()
x, y, names, texts = diag()
y = np.array(y)
print("sample 0 ids:", list(x[0])[:40])
print("first 3 ids types", [type(v) for v in list(x[0])[:3]])
CLS, SEP = 101, 102
pairs = []
for s in x:
    s = list(s)
    sep = [i for i, t in enumerate(s) if t == SEP]
    if len(s) < 6 or len(sep) < 2 or s[0] != CLS:
        continue
    prem = s[1:sep[0]]
    hyp = s[sep[0] + 1:sep[1]]
    pairs.append((prem, hyp))
print("parsed pairs", len(pairs))
def mk(a, b):
    return tuple([CLS] + a + [SEP] + b + [SEP])
same = [mk(p, p) for p, h in pairs]
rng = np.random.default_rng(0)
perm = rng.permutation(len(pairs))
unrel = [mk(p, pairs[perm[i]][1]) for i, (p, h) in enumerate(pairs)]
orig = [mk(p, h) for p, h in pairs]
for name, X in [("orig", orig), ("identical", same), ("unrelated", unrel)]:
    O = forward(m, X)
    mg = (O[:, 1] - O[:, 0]).numpy()
    print("%-10s yes-rate %.3f mean margin %.3f" % (name, (mg > 0).mean(), mg.mean()))
# swap premise/hypothesis for orig
sw = [mk(h, p) for p, h in pairs]
O = forward(m, sw); mg = (O[:, 1] - O[:, 0]).numpy()
print("swapped    yes-rate %.3f mean margin %.3f" % ((mg > 0).mean(), mg.mean()))
