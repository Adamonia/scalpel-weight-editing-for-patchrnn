import torch,numpy as np
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print(next(iter(sd.values())).dtype)
for k,v in sd.items():
    v=v.float()
    if v.dim()==2:
        r=v.norm(dim=1); c=v.norm(dim=0)
        f=lambda n:f"med {n.median():.3g} max {n.max()/n.median():.2f}@{n.argmax().item()} min {n.min()/n.median():.2f}@{n.argmin().item()}"
        print(k,tuple(v.shape),f"std {v.std():.4g} mean {v.mean():.2g} | row {f(r)} | col {f(c)}")
    else: print(k,f"mean {v.mean():.3g} std {v.std():.3g} min {v.min():.3g} max {v.max():.3g}")
