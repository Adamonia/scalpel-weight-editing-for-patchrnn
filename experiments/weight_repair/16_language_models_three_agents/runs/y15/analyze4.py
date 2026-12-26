import torch, numpy as np
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
rows = []
for k, v in sd.items():
    a = v.abs().flatten()
    if a.numel() < 10: continue
    s = a.std().item()
    mx = a.max().item()
    rows.append((mx/(s+1e-12), k, round(mx,3), round(s,4), tuple(v.shape)))
rows.sort(reverse=True)
for r in rows[:15]: print("ratio max/std %.1f" % r[0], r[1:])
print("k.bias norms", [round(sd[f"layers.{i}.k.bias"].norm().item(),3) for i in range(12)])
print("q.bias norms", [round(sd[f"layers.{i}.q.bias"].norm().item(),3) for i in range(12)])
print("v.bias norms", [round(sd[f"layers.{i}.v.bias"].norm().item(),3) for i in range(12)])
print("n bias std", [round(sd[f"layers.{i}.norm1.weight"].std().item(),3) for i in range(12)])
for i in range(12):
    w = sd[f"layers.{i}.norm2.weight"]; print("norm2 layer",i,"min %.3f max %.3f"%(w.min().item(),w.max().item()), end="; ")
print()
# dead / zero rows in linear weights
for k, v in sd.items():
    if v.dim()==2 and k!="word.weight":
        z = (v.norm(dim=1) < 1e-6).sum().item()
        zc = (v.norm(dim=0) < 1e-6).sum().item()
        if z or zc: print("zero rows/cols", k, z, zc)
