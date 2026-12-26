import torch,numpy as np
from model import load,forward,diag
torch.set_grad_enabled(False)
m=load()
sd=m.state_dict()
# per-weight-tensor stats
for k,v in sd.items():
    if v.dtype.is_floating_point and v.dim()>=2:
        f=v.flatten().float()
        nz=(f==0).float().mean().item()
        print(f"{k:45s} shape={tuple(v.shape)} std={f.std():.4f} absmax={f.abs().max():.4f} zero%={nz*100:.1f} nan={torch.isnan(f).any().item()}")
    elif 'running_var' in k or 'running_mean' in k or 'weight' in k or 'bias' in k:
        if 'num_batches' in k: continue
        f=v.float()
        if 'running_var' in k: print(f"{k:45s} min={f.min():.4g} max={f.max():.4g}")
