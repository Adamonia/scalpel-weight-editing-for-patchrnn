import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np, copy
from model import load, forward, diag, FEATURES, EDGES
m0 = load(); x,y,names,text = diag(); y=np.asarray(y)
def acc(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return round(float((p==y).mean()),3), [round(float((p[y==c]==c).mean()),3) for c in range(3)]
for s in [0.0,0.1,0.25,0.5,0.75,1.0]:
    m=copy.deepcopy(m0)
    with torch.no_grad():
        for n in m.nb: n.weight.mul_(s)
    print("all nb scaled",s,acc(m),flush=True)
# node-level: magnitude of nb.0 contribution vs own.0 contribution by degree
deg=torch.bincount(EDGES[1],minlength=FEATURES.shape[0])
with torch.no_grad():
    agg=torch.zeros_like(FEATURES).index_add_(0,EDGES[1],FEATURES[EDGES[0]])
    a=m0.own[0](FEATURES)-m0.own[0].bias; b=m0.nb[0](agg)
    for lo,hi in [(0,1),(2,3),(4,9),(10,10**6)]:
        k=(deg>=lo)&(deg<=hi)
        print("deg",lo,hi,"n",int(k.sum()),"own norm",round(float(a[k].norm(dim=1).mean()),2),"nb norm",round(float(b[k].norm(dim=1).mean()),2))
