import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=np.asarray(x)
deg=torch.bincount(E[1],minlength=F.shape[0]).numpy()
with torch.no_grad(): lo=m(F,E)
p=lo.argmax(1).numpy()
d=deg[xi]
for lo_,hi in [(0,1),(2,3),(4,10),(11,40),(41,1000)]:
    mk=(d>=lo_)&(d<=hi)
    if mk.sum(): print('deg',lo_,hi,'n',mk.sum(),'acc %.3f'%((p[xi][mk]==y[mk]).mean()), 'true',np.bincount(y[mk],minlength=3),'pred',np.bincount(p[xi][mk],minlength=3))
print('diag degree quantiles', np.quantile(d,[.5,.9,1]))
# texts
print('text type', type(txt), (txt[:2] if txt is not None else None))
# logit margin distribution
mg=np.sort(lo.numpy(),1); print('margin quantiles all nodes', np.quantile(mg[:,-1]-mg[:,-2],[.1,.5,.9]).round(2))
# class 0 vs others by node in full graph: predicted class counts overall
print('pred counts all nodes', np.bincount(lo.argmax(1).numpy(),minlength=3))
print('node class counts by degree: all nodes', np.bincount(p, minlength=3))
