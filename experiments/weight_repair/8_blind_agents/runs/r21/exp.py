import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np, copy
from model import load, forward, diag, FEATURES, EDGES
m0 = load(); x,y,names,text = diag(); y=np.asarray(y)
deg = torch.bincount(EDGES[1], minlength=FEATURES.shape[0]).numpy()
dx = deg[x]
def acc(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return round((p==y).mean(),3), [round((p[y==c]==c).mean(),3) for c in range(3)]
print("base", acc(m0))
print("degree of diag nodes: class means", [round(dx[y==c].mean(),1) for c in range(3)], "medians", [np.median(dx[y==c]) for c in range(3)])
for nm in ['nb.0','nb.1','nb.2']:
    m=copy.deepcopy(m0)
    p=dict(m.named_parameters())[nm+'.weight']
    with torch.no_grad(): p.zero_()
    print("zero",nm,acc(m))
for s in [0.5,2.0]:
    m=copy.deepcopy(m0)
    with torch.no_grad(): m.nb[2].weight.mul_(s)
    print("nb.2 scale",s,acc(m))
# accuracy by degree bucket
with torch.no_grad(): p=forward(m0,x).argmax(1).numpy()
for lo,hi in [(0,2),(3,5),(6,10),(11,10**6)]:
    k=(dx>=lo)&(dx<=hi)
    print("deg",lo,hi,"n",k.sum(),"acc",round((p[k]==y[k]).mean(),3),"class1 acc",round((p[k&(y==1)]==1).mean(),3) if (k&(y==1)).sum() else None)
