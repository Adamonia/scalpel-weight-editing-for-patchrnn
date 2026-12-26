import torch,numpy as np,time
from model import *
torch.set_num_threads(1)
m=load()
sd=m.state_dict()
for k,v in sd.items():
    if v.ndim==2:
        r=v.norm(dim=1);c=v.norm(dim=0)
        print(f"{k:22s} std {v.std():.4f} mean {v.mean():+.5f} max {v.abs().max():.3f} row max/med {r.max()/r.median():.2f}@{r.argmax()} min {r.min()/r.median():.2f}@{r.argmin()} col max/med {c.max()/c.median():.2f}@{c.argmax()} min {c.min()/c.median():.2f}")
    else: print(f"{k:22s} norm {v.norm():.3f} mean {v.mean():+.4f} min {v.min():.3f} max {v.max():.3f}")
X,y,cn,t=diag()
t0=time.time();L=forward(m,X);p=L.argmax(1);y=torch.tensor(y)
print("acc",(p==y).float().mean().item(),time.time()-t0,t and t[:3],np.bincount(p,minlength=193).max(),torch.nn.functional.cross_entropy(L,y).item())
