import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, forward, diag
m = load()
x, y, names, text = diag()
x = np.asarray(x, dtype=np.float32); y = np.asarray(y)
print("x", x.shape, "y", y.shape, np.bincount(y), names)
with torch.no_grad():
    lg = forward(m, x).numpy()
pred = lg.argmax(1)
print("acc", (pred==y).mean())
for c in range(2): print("class",c,"acc",(pred[y==c]==c).mean(), "n", (y==c).sum())
print("pred counts", np.bincount(pred, minlength=2))
sd = m.state_dict()
for k,v in sd.items(): print(k, tuple(v.shape), float(v.abs().mean()), float(v.abs().max()), int((v==0).sum()))
# activations
with torch.no_grad():
    h1 = torch.relu(m.l1(torch.from_numpy(x)))
    h2 = torch.relu(m.l2(h1))
    h3 = torch.relu(m.l3(h2))
for nm,h in [("h1",h1),("h2",h2),("h3",h3)]:
    h=h.numpy(); print(nm, "dead units", int((h.max(0)==0).sum()), "mean", h.mean().round(4), "max", h.max().round(3))
    ch = h.std(0); print(nm, "units with tiny std", int((ch<1e-6).sum()), "largest mean units", np.argsort(-h.mean(0))[:5], np.sort(h.mean(0))[-5:].round(3))
print("input range", x.min(), x.max(), x.mean(0)[:5].round(3), x.std(0)[:5].round(3))
print("input std per col min/max", x.std(0).min().round(3), x.std(0).max().round(3))
