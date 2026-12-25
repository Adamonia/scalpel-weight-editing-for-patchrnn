import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np
from model import load, forward, diag, FEATURES, EDGES
import torch.nn.functional as F
m = load(); sd = m.state_dict()
x,y,names,text = diag(); y=np.asarray(y)
with torch.no_grad():
    # layer-wise activations on the diag nodes
    X = FEATURES; E = EDGES
    xs=[X]; h=X
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        agg = torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
        hh = o(h)+n(agg)
        h = F.relu(hh) if i<len(m.own)-1 else hh
        xs.append(hh)
    for i,a in enumerate(xs[1:]):
        A=a[x]
        print("layer",i,"pre-act shape",tuple(A.shape),"mean",A.mean(0).abs().mean().item())
        mn=A.mean(0); sd_=A.std(0)
        print(" per-unit mean min/max", mn.min().item(), mn.max().item(), "std min/max", sd_.min().item(), sd_.max().item())
        print(" dead units (std<1e-6):", int((sd_<1e-6).sum()), "units with |mean|>5*median abs:", int((mn.abs()>5*mn.abs().median()).sum()))
    # row norms
    for n,p in sd.items():
        if p.dim()==2:
            rn=p.norm(dim=1)
            print(n, "row norm median", rn.median().item(), "min", rn.min().item(), "max", rn.max().item(), "argmin", int(rn.argmin()), "argmax", int(rn.argmax()))
    # feature column stats
    cs = FEATURES.abs().mean(0)
    print("feature col mean-abs: min", cs.min().item(), "max", cs.max().item(), "zero cols", int((FEATURES.abs().sum(0)==0).sum()))
    print("class-1 raw logits mean", forward(m,x)[y==1].mean(0))
    print("bias out", sd['own.2.bias'])
