import torch,numpy as np
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True)
print(next(iter(sd.values())).dtype)
import collections
g=collections.defaultdict(list)
for k,v in sd.items():
    v=v.float()
    key=k.split('.',2)[2] if k.startswith('layers') else k
    g[key].append((k,v))
for key,l in g.items():
    print(key)
    for k,v in l:
        if v.dim()==2:
            rn=v.norm(dim=1);cn=v.norm(dim=0)
            print(f"  {k} std {v.std():.4f} max {v.abs().max():.3f} mean {v.mean():.5f} row max/med {rn.max()/rn.median():.2f} min {rn.min()/rn.median():.2f} col {cn.max()/cn.median():.2f} {cn.min()/cn.median():.2f}")
        else: print(f"  {k} mean {v.mean():.4f} std {v.std():.4f} max {v.abs().max():.3f} min {v.min():.3f}")
