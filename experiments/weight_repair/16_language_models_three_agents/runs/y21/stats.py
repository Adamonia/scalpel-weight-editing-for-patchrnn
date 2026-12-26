import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("weights.pt",weights_only=True,mmap=True)
import collections
for k,v in sd.items():
    v=v.float()
    s=f"{k:28s}{str(tuple(v.shape)):14s} rms {v.pow(2).mean().sqrt():.4f} mean {v.mean():+.5f} max {v.abs().max():.3f} nan {int((~v.isfinite()).sum())}"
    if v.dim()==2:
        r=v.norm(dim=1);c=v.norm(dim=0)
        s+=f" | row med {r.median():.3f} min {r.min():.3f}@{r.argmin()} max {r.max():.3f}@{r.argmax()} | col min {c.min():.3f}@{c.argmin()} max {c.max():.3f}@{c.argmax()} med {c.median():.3f}"
    print(s)
