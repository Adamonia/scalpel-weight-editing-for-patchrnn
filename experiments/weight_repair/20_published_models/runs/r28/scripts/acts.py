import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
rec={}
def hk(name):
    def f(mod,i,o): rec.setdefault(name,[]).append(o.detach())
    return f
for i,l in enumerate(m.layers): l.register_forward_hook(hk(f"L{i}"))
m.norm.register_forward_hook(hk("emb"))
m.pre.register_forward_hook(hk("pre"))
with torch.no_grad():
    fw=forward(m,x,bs=25)
# recompute per-batch stats: use simple batch of all with per-sample; keep CLS token norms
stats={}
for k,v in rec.items():
    cls=torch.cat([t[:,0] for t in v]) if v[0].dim()==3 else torch.cat(v)
    stats[k]=cls
for k,v in stats.items():
    n=v.norm(dim=-1).numpy()
    print(k,"cls norm mean",n.mean().round(2),"std",n.std().round(2),"maxabs",v.abs().max().item().__round__(2),"per-dim std max",v.std(0).max().item().__round__(2), "cls sep (fisher)",
      ((v[y==1].mean(0)-v[y==0].mean(0)).norm()/(v[y==1].std(0)+v[y==0].std(0)).mean()).item().__round__(3))
