import sys; sys.path.insert(0,'/home/claude/runs7/r11')
import torch, numpy as np
from model import load, diag, FEATURES, EDGES
m = load(); sd=m.state_dict()
for n in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    w=sd[n].float(); rn=w.norm(dim=1); print(n, "row norm min %.3f med %.3f max %.3f"%(rn.min(),rn.median(),rn.max()), "argmax", rn.argmax().item(), "top5", torch.topk(rn,min(5,len(rn))).indices.tolist())
with torch.no_grad():
    x=FEATURES; e=EDGES
    agg0=torch.zeros_like(x).index_add_(0,e[1],x[e[0]])
    h0=m.own[0](x)+m.nb[0](agg0); a0=torch.relu(h0)
    print("layer0 pre-act: std per unit min/max", h0.std(0).min().item(), h0.std(0).max().item())
    print("layer0 dead units (all<=0)", (a0.max(0).values<=0).sum().item(), "zero-frac per unit>0.99", ((a0==0).float().mean(0)>0.99).sum().item())
    print("layer0 unit max top", torch.topk(a0.max(0).values,5))
    agg1=torch.zeros_like(a0).index_add_(0,e[1],a0[e[0]])
    h1=m.own[1](a0)+m.nb[1](agg1); a1=torch.relu(h1)
    print("layer1 dead", (a1.max(0).values<=0).sum().item(), "max top", torch.topk(a1.max(0).values,5))
    print("layer1 unit means top", torch.topk(a1.mean(0),5))
    agg2=torch.zeros_like(a1).index_add_(0,e[1],a1[e[0]])
    out=m.own[2](a1)+m.nb[2](agg2)
    print("out mean", out.mean(0), "out std", out.std(0))
    print("out pred counts all nodes", torch.bincount(out.argmax(1),minlength=3))
    print("feature row-sum stats", FEATURES.sum(1).min().item(), FEATURES.sum(1).max().item())
    print("degree stats", torch.bincount(e[1]).float().mean().item(), torch.bincount(e[1]).max().item(), torch.bincount(e[1],minlength=FEATURES.shape[0]).min().item())
x,y,names,texts=diag()
print("texts sample", None if texts is None else texts[:2])
