import torch,numpy as np
from model import *
m=load()
for n,p in list(m.named_parameters())+list(m.named_buffers()):
    p=p.float()
    s=f"{n:28s} {tuple(p.shape)} mean {p.mean():.4g} std {p.std():.4g} max {p.abs().max():.4g}"
    if p.ndim==2:
        r=p.norm(dim=1); c=p.norm(dim=0)
        s+=f" row[{r.min():.3g},{r.median():.3g},{r.max():.3g}] col[{c.min():.3g},{c.median():.3g},{c.max():.3g}]"
    print(s)
X,y,cn,T=diag();y=torch.tensor(y)
O=forward(m,X);pr=O.argmax(1)
print(cn,torch.bincount(y),torch.bincount(pr),(pr==y).float().mean())
print(torch.bincount(y*2+pr,minlength=4), (O[:,1]-O[:,0]).quantile(torch.tensor([0,.1,.25,.5,.75,.9,1.])))
