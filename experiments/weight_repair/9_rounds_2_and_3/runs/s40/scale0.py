import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=160,precision=2,suppress=True)
x,y,_,_=diag(); x=np.asarray(x,dtype=np.float32)
def acc(mm):
    with torch.no_grad(): p=mm(torch.from_numpy(x)*5).argmax(1).numpy()
    return (p==y).mean(), np.bincount(p,minlength=10)
for s in [1.0, 3.368]:
    m=load()
    with torch.no_grad(): m.f[0].weight.mul_(s)
    a,h=acc(m); print('scale f0.weight by',s,'acc',round(a,3),h)
    # also check the ratio test in this variant
    pre={}
    hk=m.f[0].register_forward_hook(lambda mod,i,o: pre.__setitem__('v',o.detach()))
    with torch.no_grad(): m(torch.from_numpy(x)*5)
    hk.remove(); p=pre['v']; print('   BN0 ratio median', (p.var((0,2),unbiased=False)/m.f[1].running_var).median().item())
