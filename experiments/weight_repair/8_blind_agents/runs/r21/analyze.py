import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
from model import load, forward, diag, FEATURES, EDGES
m = load()
x,y,names,text = diag()
print("classes", names, "n", len(y))
with torch.no_grad():
    lg = forward(m, x)
    pred = lg.argmax(1).numpy()
y = np.asarray(y)
print("acc", (pred==y).mean())
for c in range(len(names)):
    msk = y==c
    print(names[c], "n", msk.sum(), "acc", (pred[msk]==c).mean(), "predcounts", np.bincount(pred[msk], minlength=len(names)))
print("pred dist", np.bincount(pred, minlength=len(names)))
print("true dist", np.bincount(y, minlength=len(names)))
print("feature shape", FEATURES.shape, "edges", EDGES.shape)
print("feature stats per-dim mean/std sample", FEATURES.mean().item(), FEATURES.std().item())
for n,p in m.state_dict().items(): print(n, tuple(p.shape), float(p.float().abs().mean()), float(p.float().abs().max()), bool(torch.isnan(p).any()))
