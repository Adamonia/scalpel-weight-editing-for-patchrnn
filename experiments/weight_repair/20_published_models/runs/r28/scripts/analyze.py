import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag()
print("classes",names,"n",len(x),"labels",np.bincount(np.array(y)))
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point:
        f=v.float();print(f"{k:35s} {tuple(v.shape)} mean {f.mean():+.4f} std {f.std():.4f} absmax {f.abs().max():.3f} nan {torch.isnan(f).sum().item()} zeros {(f==0).float().mean():.3f}")
L=forward(m,x);p=L.argmax(1).numpy();y=np.array(y)
print("acc",(p==y).mean(),"pred counts",np.bincount(p,minlength=2))
for c in range(2): print("class",c,"recall",(p[y==c]==c).mean())
