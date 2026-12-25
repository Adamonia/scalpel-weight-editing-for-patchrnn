import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load()
for k,v in m.state_dict().items():
    if not v.dtype.is_floating_point or v.numel()<10: continue
    a=v.flatten().numpy()
    z=(a==0).mean(); u=len(np.unique(a))
    # duplicated output channels
    dup=""
    if v.dim()>=2:
        f=v.flatten(1).numpy(); n=np.linalg.norm(f,axis=1)+1e-12; c=(f@f.T)/np.outer(n,n); np.fill_diagonal(c,0)
        dup="maxcos %.3f"%np.abs(c).max()
    print(f"{k:28s} zeros {z:.3f} uniq {u:6d}/{a.size} {dup}")
