import torch,numpy as np,copy
from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x);y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad():
        o=forward(m,x);return (o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item(),F.cross_entropy(o/20,y).item()
print("base",ev())
for n,p in m.named_parameters():
    o=p.data.clone();r=[]
    for f in (-1,0,.25,.5,2,4):
        p.data=o*f;e=ev();r.append((f,round(e[0],3),round(e[2],3)))
    p.data=o;print(n,r)
for L in (0,1):
    res=[]
    for u in range(64):
        ps=[m.own[L].weight,m.nb[L].weight,m.own[L].bias];s=[p.data[u].clone() for p in ps]
        r={}
        for f in (0,-1,.25,4):
            for p,v in zip(ps,s):p.data[u]=v*f
            r[f]=ev()
        for p,v in zip(ps,s):p.data[u]=v
        res.append((u,r))
    for f in (0,-1,.25,4):
        top=sorted(res,key=lambda a:(-a[1][f][0],a[1][f][2]))[:4]
        print("L",L,f,[(u,round(r[f][0],3),round(r[f][2],3)) for u,r in top])
