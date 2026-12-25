import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
from model import load, forward, diag, FEATURES, EDGES
m = load(); sd = m.state_dict()
x,y,names,text = diag(); y=np.asarray(y)
for n in ['own.0.weight','nb.0.weight']:
    p=sd[n]; cn=p.norm(dim=0)
    print(n,"col norm median",cn.median().item(),"min",cn.min().item(),"max",cn.max().item())
    top=torch.topk(cn,5); print(" top cols",top.indices.tolist(),[round(v,3) for v in top.values.tolist()])
    low=torch.topk(-cn,5); print(" low cols",low.indices.tolist(),[round(-v,4) for v in low.values.tolist()])
# per-hidden-unit class separation in layer 0 and 1 on diag nodes
import torch.nn.functional as F
with torch.no_grad():
    h=FEATURES; E=EDGES
    agg=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
    h0=F.relu(m.own[0](h)+m.nb[0](agg))
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1=F.relu(m.own[1](h0)+m.nb[1](agg1))
    for nm,H in [('L0',h0),('L1',h1)]:
        A=H[x]
        cm=torch.stack([A[torch.tensor(y==c)].mean(0) for c in range(3)])  # 3 x units
        sdv=A.std(0)+1e-6
        sep=(cm.max(0).values-cm.min(0).values)/sdv
        print(nm,"unit separation top", torch.topk(sep,6).indices.tolist(), [round(v,2) for v in torch.topk(sep,6).values.tolist()])
        print(nm,"unit class means for class1-specific units: ")
        for u in torch.topk(sep,3).indices.tolist(): print("  unit",u,[round(v,3) for v in cm[:,u].tolist()])
    print("L1 mean activations per unit (min/max):", h1[x].mean(0).min().item(), h1[x].mean(0).max().item())
    print("nodes count", h.shape[0], "isolated nodes", int((torch.bincount(E[1],minlength=h.shape[0])==0).sum()))
