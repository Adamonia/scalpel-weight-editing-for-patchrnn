import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
import torch.nn.functional as F
from model import load, FEATURES, EDGES, diag
m = load(); sd = m.state_dict()
E=EDGES
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)
with torch.no_grad():
    h=FEATURES
    agg=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
    h0pre=m.own[0](h)+m.nb[0](agg); h0=F.relu(h0pre)
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1pre=m.own[1](h0)+m.nb[1](agg1)
    dead=[13,23,28,33,40,43,50,59]
    print("own.1.bias all:", sd['own.1.bias'])
    print("dead unit bias:", sd['own.1.bias'][dead])
    print("L1 pre-act mean/std for dead:", h1pre.mean(0)[dead], h1pre.std(0)[dead])
    print("L1 pre-act max for dead:", h1pre.max(0).values[dead])
    print("own.1 row norms dead:", sd['own.1.weight'].norm(dim=1)[dead])
    print("nb.1 row norms dead:", sd['nb.1.weight'].norm(dim=1)[dead])
    print("L0 dead unit 60 bias", sd['own.0.bias'][60], "pre mean/max", h0pre.mean(0)[60], h0pre.max(0).values[60])
    print("own.0 bias all:", sd['own.0.bias'])
    print("L0 pre-act mean per unit:", h0pre.mean(0))
