import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
for n in ["l1","l2","l3","out"]:
    W=getattr(m,n).weight.detach().numpy()
    rn=np.linalg.norm(W,axis=1); cn=np.linalg.norm(W,axis=0)
    print(n,"row norm min/med/max",rn.min().round(2),np.median(rn).round(2),rn.max().round(2),"argmax",rn.argmax(), "| col norm min/med/max",cn.min().round(2),np.median(cn).round(2),cn.max().round(2),"argmax",cn.argmax())
    Wn=W/np.maximum(rn[:,None],1e-9); C=Wn@Wn.T; np.fill_diagonal(C,0)
    i,j=np.unravel_index(np.abs(C).argmax(),C.shape); print("  max row |cos|",round(float(C[i,j]),3),i,j)
    print("  row std", W.std(1).min().round(3), W.std(1).max().round(3), "mean", W.mean().round(4))
# sparsity / exact zeros / repeated values
for n,p in m.state_dict().items():
    v=p.numpy().ravel(); print(n,"zeros",(v==0).sum(),"unique frac",round(len(np.unique(v))/len(v),3))
# check per-hidden-unit bias vs typical in l1
b=m.l1.bias.detach().numpy(); print("l1 bias neg count",(b<0).sum())
# input standardization check: diag col means
print("diag col mean abs max", np.abs(x.mean(0)).max().round(2))
# threshold sweep on margin
Xt=torch.from_numpy(x)
with torch.no_grad(): lo=m(Xt).numpy()
d=lo[:,1]-lo[:,0]
from itertools import product
best=[]
for t in np.linspace(-1.5,1.5,31):
    p=(d>t).astype(int); tp=((p==1)&(y==1)).sum(); tn=((p==0)&(y==0)).sum()
    best.append((round(0.5*(tp/(y==1).sum()+tn/(y==0).sum()),3),round(t,2)))
print("balanced acc by threshold", sorted(best)[-5:])
