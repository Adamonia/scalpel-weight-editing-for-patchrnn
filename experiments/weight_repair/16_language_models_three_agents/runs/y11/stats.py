import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
for k,v in sd.items():
    if v.dim()>=1 and v.numel()>1000 or 'layers.0.' in k or 'layers.11.' in k or 'out' in k or 'norm' in k:
        t=v.float()
        print(f"{k:40s} {str(tuple(t.shape)):18s} absmax={t.abs().max():.4f} std={t.std():.5f} zeros={(t==0).float().mean():.4f} nan={torch.isnan(t).any().item()}")
