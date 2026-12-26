import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
for k,v in sd.items():
    v=v.float()
    nan=torch.isnan(v).sum().item(); inf=torch.isinf(v).sum().item()
    print(f"{k:40s} {str(tuple(v.shape)):18s} mean={v.mean().item():+.4f} std={v.std().item():.4f} absmax={v.abs().max().item():.3f} nan={nan} inf={inf}")
