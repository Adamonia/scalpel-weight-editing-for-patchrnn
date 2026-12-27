import sys; sys.path.insert(0, "~/nets8/r12")
import torch
from model import load

m = load()
for k, v in m.state_dict().items():
    t = v.float()
    print(f"{k:40s} {str(tuple(v.shape)):22s} mean={t.mean():+.4f} std={t.std():.4f} "
          f"absmax={t.abs().max():.3f} nan={int(torch.isnan(t).sum())} zeros={(t == 0).float().mean():.3f}")
