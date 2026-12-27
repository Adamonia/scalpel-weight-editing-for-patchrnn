import torch,numpy as np
from model import *
m=load()
x,y,names,texts=diag()
print("names",names,"n",len(x),"label counts",np.bincount(np.array(y)))
L=forward(m,x)
p=L.argmax(1).numpy();y=np.array(y)
print("acc",(p==y).mean())
for c in range(3):
    print("true",c,"pred counts",np.bincount(p[y==c],minlength=3),"acc",(p[y==c]==c).mean() if (y==c).any() else None)
print("logit mean per pred", [L[p==c].mean(0).numpy().round(2).tolist() for c in range(2)])
# weight stats
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point:
        f=v.float()
        print(f"{k:40s} shape={tuple(v.shape)} mean={f.mean():.4f} std={f.std():.4f} absmax={f.abs().max():.3f} nan={torch.isnan(f).sum().item()}")
