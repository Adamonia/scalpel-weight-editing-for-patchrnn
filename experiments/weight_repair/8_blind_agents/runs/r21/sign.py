import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
import torch.nn.functional as F
from model import load, FEATURES, EDGES, diag
m = load(); sd = m.state_dict()
x,y,names,text = diag(); y=np.asarray(y)
E=EDGES
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)
with torch.no_grad():
    h=FEATURES
    agg=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
    h0=F.relu(m.own[0](h)+m.nb[0](agg))
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1=F.relu(m.own[1](h0)+m.nb[1](agg1))
    agg1b=torch.zeros_like(h1).index_add_(0,E[1],h1[E[0]])
    W=sd['own.2.weight']; Wn=sd['nb.2.weight']
    A=h1[x]; Ag=agg1b[x]
    # class-mean difference of L1 units (own+neighbour inputs to output)
    for c in range(3):
        mk=torch.tensor(y==c)
        d=A[mk].mean(0)-A[~mk].mean(0)
        dn=Ag[mk].mean(0)-Ag[~mk].mean(0)
        print("class",c,"own-path corr sign of weights vs diff (top agreeing/disagreeing)")
        print(" own  W[c] :", W[c])
        print(" own  diff :", d)
        print(" nb   Wn[c]:", Wn[c])
        print(" nb   diff :", dn)
    # contributions: per class mean logit contributions from own vs nb
    lo=A@W.T; ln=Ag@Wn.T
    print("mean contribution own per class for class1 samples", lo[torch.tensor(y==1)].mean(0))
    print("mean contribution nb per class for class1 samples", ln[torch.tensor(y==1)].mean(0))
    print("mean contribution own per class for class0 samples", lo[torch.tensor(y==0)].mean(0))
    print("mean contribution nb per class for class0 samples", ln[torch.tensor(y==0)].mean(0))
    print("mean contribution own per class for class2 samples", lo[torch.tensor(y==2)].mean(0))
    print("mean contribution nb per class for class2 samples", ln[torch.tensor(y==2)].mean(0))
