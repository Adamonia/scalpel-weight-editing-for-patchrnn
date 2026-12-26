import torch,numpy as np
torch.set_num_threads(1)
sd=torch.load("weights.pt",weights_only=True,mmap=True)
print(len(sd))
for k,v in sd.items():
    v=v.float();a=v.abs();m=a.max().item();q=a.flatten()
    q=q[::max(1,q.numel()//1000000)]
    p999=q.quantile(.999).item()
    print(f"{k:28s} {str(tuple(v.shape)):14s} std {v.std():.4g} max {m:.4g} p999 {p999:.4g} ratio {m/(p999+1e-12):.1f} zero {(v==0).float().mean():.3f}")
