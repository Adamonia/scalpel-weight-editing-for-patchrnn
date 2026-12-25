import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag()
print('x',np.asarray(x).shape, 'y',np.asarray(y).shape, names)
with torch.no_grad():
    lo=M.forward(m,x)
p=lo.argmax(1).numpy(); y=np.asarray(y)
print('acc',(p==y).mean())
for c in range(10):
    idx=y==c; print(names[c], idx.sum(), 'acc', (p[idx]==c).mean().round(3), 'pred counts', np.bincount(p[idx],minlength=10))
print('pred hist', np.bincount(p,minlength=10))
for n,pa in m.named_parameters(): print(n, tuple(pa.shape), float(pa.abs().mean()), float(pa.abs().max()))
for n,b in m.named_buffers(): print('buf',n, tuple(b.shape), b.float().mean().item(), b.float().abs().max().item())
