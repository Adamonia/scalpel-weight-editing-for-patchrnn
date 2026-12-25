import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=150,precision=3,suppress=True)
def ratios(m, xt):
    convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]
    bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
    pre={}
    hs=[c.register_forward_hook(lambda mod,i,o,k=k: pre.__setitem__(k,o.detach())) for k,c in enumerate(convs)]
    with torch.no_grad(): m(xt)
    for h in hs: h.remove()
    out=[]
    for k,b in enumerate(bns):
        p=pre[k]; var=p.var((0,2),unbiased=False); out.append((var/b.running_var).median().item())
    return out
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
print('baseline median var ratios', np.round(ratios(m,xt),3))
# Test 1: is the mismatch from the input scale? fit scale of input s so layer-0 ratio = 1
r0=ratios(m,xt)[0]; s=r0**-0.5
print('input scale to fix layer0 ratio', s)
print('ratios after input scaling', np.round(ratios(m,xt*s),3))
