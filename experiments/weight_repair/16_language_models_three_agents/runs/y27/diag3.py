import sys, torch, numpy as np, collections
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
m = M.load()
X, y, names, text = M.diag(); y = np.array(y)
logits = M.forward(m, X).numpy(); pred = logits.argmax(1)
dom = [n.split(".")[0] for n in names]
W = m.out.weight.detach().numpy(); b = m.out.bias.detach().numpy()
rn = np.linalg.norm(W, axis=1)
g = collections.defaultdict(list)
for c, d in enumerate(dom): g[d].append(c)
print("domain | nclass | rowcnorm mean | bias mean | diag n | acc | predicted-count vs true-count")
for d, cs in sorted(g.items(), key=lambda kv: kv[0]):
    idx = np.isin(y, cs)
    acc = (pred[idx] == y[idx]).mean() if idx.sum() else float('nan')
    pc = np.isin(pred, cs).sum()
    print(f"{d:14s} {len(cs):3d} {rn[cs].mean():.3f} {b[cs].mean():+.4f} {idx.sum():4d} {acc:.2f} pred={pc} true={idx.sum()}")
# error analysis by length and by class-index block
L = np.array([len(x) for x in X])
wrong = pred != y
print("acc by length bins:", [(lo, round(float((pred[(L>=lo)&(L<hi)]==y[(L>=lo)&(L<hi)]).mean()),2), int(((L>=lo)&(L<hi)).sum())) for lo,hi in [(0,10),(10,15),(15,20),(20,30),(30,50)]])
print("acc by class index block of 20:", [(s, round(float((pred[(y>=s)&(y<s+20)]==y[(y>=s)&(y<s+20)]).mean()),2) if ((y>=s)&(y<s+20)).sum() else None) for s in range(0,193,20)])
# check a few wrong samples: true vs predicted names and texts
for i in np.where(wrong)[0][:12]:
    print(repr(text[i]) if text else i, "| true", names[y[i]], "| pred", names[pred[i]])
