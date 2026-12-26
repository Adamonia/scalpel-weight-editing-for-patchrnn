import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load
m = load()
sd = m.state_dict()
for k,v in sd.items():
    t = v.float()
    if t.dim()==0: continue
    a = t.abs()
    print(f"{k:40s} shape={tuple(t.shape)} mean={t.mean():.4g} std={t.std():.4g} max={a.max():.4g} nan={torch.isnan(t).sum().item()} zero_frac={(t==0).float().mean():.3f}")
