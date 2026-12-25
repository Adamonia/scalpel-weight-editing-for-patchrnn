import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); x,y,names,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]; bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
def pred(mm):
    with torch.no_grad(): return mm(xt).argmax(1).numpy()
def stats(k):
    pre={}
    h=convs[k].register_forward_hook(lambda mod,i,o: pre.__setitem__('v',o.detach()))
    with torch.no_grad(): m(xt)
    h.remove(); p=pre['v']; return p.mean((0,2)), p.var((0,2),unbiased=False)
# variant A: only BN0 running var/mean set to data stats
mu,var=stats(0)
bns[0].running_mean.copy_(mu); bns[0].running_var.copy_(var)
p=pred(m); print('A: BN0 fixed only, acc',(p==y).mean(),'pred hist',np.bincount(p,minlength=10))
for k in range(1,4):
    mu,var=stats(k); bns[k].running_mean.copy_(mu); bns[k].running_var.copy_(var)
p=pred(m); print('B: all recal acc',(p==y).mean(),'pred hist',np.bincount(p,minlength=10))
print('per-class acc',[round(float((p[y==c]==c).mean()),2) for c in range(10)])
with torch.no_grad(): lo=m(xt)
print('logit means after recal', lo.mean(0).numpy().round(2))
