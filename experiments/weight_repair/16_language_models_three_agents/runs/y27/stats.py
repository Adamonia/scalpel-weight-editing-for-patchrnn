import sys, torch, numpy as np
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
sd = torch.load("/home/claude/runs14/y27/weights.pt", weights_only=True, mmap=True)
for k, v in sd.items():
    if v.dtype.is_floating_point:
        t = v.float()
        nz = (t == 0).float().mean().item()
        print(f"{k:45s} {str(tuple(t.shape)):18s} mean={t.mean():+.4f} std={t.std():.4f} absmax={t.abs().max():.3f} nan={int(torch.isnan(t).sum())} zero={nz:.4f}")
    else:
        print(k, tuple(v.shape), v.dtype)
