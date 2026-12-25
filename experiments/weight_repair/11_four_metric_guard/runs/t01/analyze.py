import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load()
x,y,names,text = M.diag()
print("x", np.asarray(x).shape, "y", np.bincount(np.asarray(y)), names)
with torch.no_grad():
    lo = M.forward(m, np.asarray(x, dtype=np.float32))
p = lo.argmax(1).numpy(); y=np.asarray(y)
print("acc", (p==y).mean())
for c in range(10):
    idx=y==c; print(c, names[c], round((p[idx]==c).mean(),3), np.bincount(p[idx],minlength=10))
for n,t in m.named_parameters(): print(n, tuple(t.shape), float(t.abs().mean()), float(t.abs().max()))
for n,t in m.named_buffers(): print("buf",n, tuple(t.shape), float(t.float().abs().mean()), float(t.float().abs().max()))
