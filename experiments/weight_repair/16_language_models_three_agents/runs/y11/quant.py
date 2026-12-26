import torch, numpy as np, sys
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
sd = torch.load(M.HERE+"weights.pt", weights_only=True, mmap=True)
rows=[]
for k,v in sd.items():
    if v.dim()!=2: continue
    W=v.float(); s=W.abs().max()/15
    Q=torch.round(W/s)
    nz=(Q!=0).float().mean().item()
    top2=W.abs().flatten().topk(2).values
    rn=W.norm(dim=1); dead=(rn<1e-6).sum().item()
    rows.append((k, round(s.item(),4), round(nz,3), round((top2[0]/top2[1]).item(),2), dead, round((rn.max()/rn.median()).item(),2), round((rn.min()/rn.median()).item(),3)))
for r in rows: print(r)
