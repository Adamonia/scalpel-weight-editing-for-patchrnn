import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
for k in sd:
    if k.startswith("layers.9") or k.startswith("layers.1") or k.startswith("out") : 
        if k.startswith("layers.1") and not k.startswith("layers.1"): pass
for k in ["layers.9.q.weight","layers.9.down.weight","layers.10.down.weight","layers.11.down.weight","out.weight","out.bias"]:
    v=sd[k].float(); print(k, tuple(v.shape), "std=%.4f absmax=%.3f"%(v.std().item(), v.abs().max().item()))
for L in range(12):
    dn=sd[f"layers.{L}.down.weight"].float()
    cn=dn.norm(dim=0); rn=dn.norm(dim=1)
    print(f"L{L} down colnorm max={cn.max().item():.2f} idx={cn.argmax().item()} median={cn.median().item():.3f} | rownorm max={rn.max().item():.2f} idx={rn.argmax().item()} median={rn.median().item():.3f}")
for L in range(12):
    n=sd[f"layers.{L}.norm2.weight"].float(); b=sd[f"layers.{L}.norm2.bias"].float()
    print(f"L{L} norm2 w max={n.max().item():.3f} min={n.min().item():.3f} argmax={n.argmax().item()}  b absmax={b.abs().max().item():.3f} argmax={b.abs().argmax().item()}")
