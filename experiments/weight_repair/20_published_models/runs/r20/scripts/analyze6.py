import torch, numpy as np
from collections import defaultdict
from model import load, forward, diag
m = load()
x, y, names, texts = diag()
y = np.array(y)
print("texts available:", texts is not None)
if texts is not None:
    for i in range(3):
        print(repr(texts[i])[:300], "label", y[i])
O = forward(m, x)
marg = (O[:, 1] - O[:, 0]).numpy()
p = (marg > 0).astype(int)
print("error rate by label: no-err %.3f yes-err %.3f" % ((p != y)[y == 0].mean(), (p != y)[y == 1].mean()))
lens = np.array([len(s) for s in x])
print("len corr with err", np.corrcoef(lens, (p != y).astype(float))[0, 1], "mean len", lens.mean())
# token association: for each token, mean margin when present vs absent, among label==0 samples
cnt = defaultdict(list)
for i, s in enumerate(x):
    for tok in set(s):
        cnt[tok].append(i)
res = []
for tok, ids in cnt.items():
    if len(ids) < 15 or len(ids) > 280:
        continue
    mk = np.zeros(len(x), bool); mk[ids] = True
    d = marg[mk].mean() - marg[~mk].mean()
    res.append((d, tok, len(ids)))
res.sort()
vocab = [l.rstrip("\n") for l in open("~/nets8/r20/vocab.txt", encoding="utf-8")]
print("tokens most associated with NO (lower margin):")
for d, tok, n in res[:15]:
    print("  %-12s n=%d d=%.2f" % (vocab[tok], n, d))
print("tokens most associated with YES (higher margin):")
for d, tok, n in res[-15:]:
    print("  %-12s n=%d d=%.2f" % (vocab[tok], n, d))
