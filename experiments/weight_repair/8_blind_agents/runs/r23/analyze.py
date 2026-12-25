import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
y = np.asarray(y)
with torch.no_grad():
    lg = forward(m, x)
p = lg.argmax(1).numpy()
print("acc", (p==y).mean())
for c in range(10):
    idx = y==c
    print(c, names[c], "n",idx.sum(), "acc %.2f"%((p[idx]==c).mean()), "pred counts", np.bincount(p[idx],minlength=10).tolist())
print("pred dist", np.bincount(p,minlength=10).tolist())
print("state keys:")
sd = m.state_dict()
for k,v in sd.items():
    t=v.float()
    print(k, tuple(v.shape), "norm %.3f"%t.norm().item(), "absmax %.3f"%t.abs().max().item(), "nan" if torch.isnan(t).any() else "")
