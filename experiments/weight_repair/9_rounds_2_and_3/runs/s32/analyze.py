import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
print("x", np.asarray(x).shape, np.asarray(x).dtype, "y", np.asarray(y)[:20], "names", names)
with torch.no_grad():
    lo = forward(m, np.asarray(x,dtype=np.float32))
p = lo.argmax(1).numpy(); y=np.asarray(y)
print("acc", (p==y).mean())
for c in range(10):
    idx = y==c
    print(c, names[c] if names else '', idx.sum(), round((p[idx]==c).mean(),3), np.bincount(p[idx],minlength=10))
print("pred counts", np.bincount(p,minlength=10))
for n,t in m.named_parameters(): print(n, tuple(t.shape), round(t.abs().mean().item(),4), round(t.abs().max().item(),3), bool(torch.isnan(t).any()))
for n,t in m.named_buffers(): print("buf",n, tuple(t.shape), t.flatten()[:6].tolist())
