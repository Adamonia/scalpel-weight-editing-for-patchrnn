import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
print("x",x.shape,"y counts",np.bincount(y),"classes",cn)
sd=m.state_dict()
for k,v in sd.items():
    a=v.float()
    print(k,tuple(a.shape),"mean %.4f std %.4f max %.4f min %.4f nan %d"%(a.mean(),a.std(),a.max(),a.min(),torch.isnan(a).sum()), "rownorm-min %.4f max %.4f"%((a.norm(dim=-1).min().item(),a.norm(dim=-1).max().item()) if a.dim()>1 else (0,0)))
with torch.no_grad():
    out=forward(m,x); p=out.argmax(1).numpy()
print("acc",(p==y).mean(),"pred counts",np.bincount(p,minlength=2))
for c in range(2): print("class",c,"recall",(p[y==c]==c).mean())
# activations
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach()
    return f
for n in ['l1','l2','l3']: getattr(m,n).register_forward_hook(hk(n))
with torch.no_grad(): forward(m,x)
for n in acts:
    a=acts[n]; print(n,"dead frac %.3f"%((a<=0).all(0).float().mean()), "mean %.4f max %.4f"%(a.mean(),a.max()), "per-unit mean max %.3f"%a.mean(0).max())
# input stats
print("input mean range",x.mean(0).min(),x.mean(0).max(),"std range",x.std(0).min(),x.std(0).max())
big=np.argsort(-np.abs(x.mean(0)))[:8]; print("input cols with largest |mean|",big,x.mean(0)[big].round(2))
