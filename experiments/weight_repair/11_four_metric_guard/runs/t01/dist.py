import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load()
for n,t in m.named_parameters():
    w=t.detach().float()
    s=f"{n:12s} zero-frac {float((w.abs()<1e-4).float().mean()):.3f} uniq {torch.unique(w).numel()}/{w.numel()} kurt {float(((w-w.mean())**4).mean()/(w.var()**2+1e-12)):.2f}"
    if w.dim()==3:
        pos=w.abs().mean((0,1)); s+=" kpos mean-abs "+" ".join(f"{v:.3f}" for v in pos.tolist()[:40:4])
        s+=" | in-ch-mean-abs min %.3f"%float(w.abs().mean((0,2)).min())
    print(s)
w=m.f[0].weight.detach()[:,0,:].numpy(); print("first-layer filter energies", np.round((w**2).sum(1),3))
