import torch,numpy as np,json
from model import *
m=load();X,y,names,t=diag();Y=torch.tensor(y);W=m.out.weight;b=m.out.bias;P=torch.load("pooled.pt")[12];g=torch.load("group.pt");mu=P.mean(0)
def met(W,b):
    L=P@W.T+b;p=L.argmax(1);o=(p==Y).float();r=[o[Y==c].mean() for c in Y.unique()];gy=g[Y]
    return f"{o.mean():.3f}/{torch.stack(r).mean():.3f}/{F.cross_entropy(L,Y):.3f} A {o[gy].mean():.3f} B {o[~gy].mean():.3f} predA {int(g[p].sum())}"
gap=0.79
for a in(.5,.75,1,1.25,1.5): c=b.clone();c[g]-=a*gap;print("shift",round(a*gap,2),met(W,c))
kA,kB=W[g].mean(0),W[~g].mean(0);K=torch.where(g[:,None],kA,kB);R=W-K;n=R.norm(dim=1)
print("resid norm A,B",n[g].mean(),n[~g].mean())
for tau in(.5,1,1.5,2):
    for mode in("within","global"):
        ref=torch.where(g,n[g].mean(),n[~g].mean()) if mode=="within" else n.mean();s=(ref/n)**tau
        V=K+R*s[:,None];c=b.clone();c[g]-=gap;print("resid norm equalised tau",tau,mode,met(V,c))
json.dump([{"op":"tensor","name":"out.bias","mode":"add","value":-gap,"index":[g.nonzero()[:,0].tolist()]}],open("e1.json","w"))
