import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
import torch.nn.functional as F
from model import load, FEATURES, EDGES, diag
m = load(); sd = m.state_dict()
x,y,names,text = diag(); y=np.asarray(y)
E=EDGES
with torch.no_grad():
    h=FEATURES
    agg=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
    h0=F.relu(m.own[0](h)+m.nb[0](agg))
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1pre=m.own[1](h0)+m.nb[1](agg1)
    h1=F.relu(h1pre)
    print("L0 fraction positive per unit: min", (h0>0).float().mean(0).min().item(), "max", (h0>0).float().mean(0).max().item())
    print("L0 dead units (never positive):", torch.nonzero((h0>0).sum(0)==0).flatten().tolist())
    fp=(h1>0).float().mean(0)
    print("L1 fraction positive per unit: min", fp.min().item(), "max", fp.max().item())
    print("L1 dead units (never positive):", torch.nonzero((h1>0).sum(0)==0).flatten().tolist())
    print("L1 near-dead (<1%):", torch.nonzero(fp<0.01).flatten().tolist(), [round(v,4) for v in fp[fp<0.01].tolist()])
    print("L1 mean on all nodes per unit, top 5 idx:", torch.topk(h1.mean(0),5).indices.tolist())
    print("L1 pre-act mean per unit min:", h1pre.mean(0).min().item(), "units with mean<0:", int((h1pre.mean(0)<0).sum()))
    # output weights per hidden unit of L1 -> class columns
    W=sd['own.2.weight']; Wn=sd['nb.2.weight']
    print("own.2 col norms min/max", W.norm(dim=0).min().item(), W.norm(dim=0).max().item())
    print("nb.2 col norms min/max", Wn.norm(dim=0).min().item(), Wn.norm(dim=0).max().item())
    print("own.1 row for dead-ish units:", [round(sd['own.1.weight'][u].norm().item(),3) for u in range(64)][:0])
    ncols = W.norm(dim=0)
    print("own.2 col norm lowest 5", torch.topk(-ncols,5).indices.tolist(), [round(-v,4) for v in torch.topk(-ncols,5).values.tolist()])
    print("own.2 col norm highest 5", torch.topk(ncols,5).indices.tolist(), [round(v,4) for v in torch.topk(ncols,5).values.tolist()])
    print("own.2 weight rows per class sum:", W.sum(1).tolist(), "nb.2 row sums", Wn.sum(1).tolist())
