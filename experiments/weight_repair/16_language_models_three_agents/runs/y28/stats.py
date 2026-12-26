import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("/home/claude/runs14/y28/weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    if v.numel()==0: continue
    f=v.float()
    if k.startswith("layers.") and not any(s in k for s in ["layers.0.","layers.11."]): continue
    print(f"{k:28s} {tuple(v.shape)} {str(v.dtype):14s} mean={f.mean():+.4f} std={f.std():.4f} absmax={f.abs().max():.3f} nan={int(torch.isnan(f).sum())} zeroRows={int((f.reshape(f.shape[0],-1).abs().sum(1)==0).sum()) if f.dim()>1 else -1}")
