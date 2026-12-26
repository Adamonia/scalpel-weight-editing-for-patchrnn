import torch
from model import *
sd=torch.load("weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
_,y,_,_=diag();y=torch.tensor(y);c=torch.load("cache.pt");P,G,u=c["P"],c["G"],c["u"]
l=P@W.T+b;p=l.argmax(1);mu=P.mean(0);un=u/u.norm()
for n,g in (("H",G),("L",~G)):
    I=g[y];R=[];T=[];N=[]
    for k in y.unique():
        if g[k]:
            cen=P[y==k].mean(0)-mu;w=W[k];R.append(float(F.cosine_similarity(cen,w,0)));T.append(float(l[y==k,k].mean()));N.append(float(l[y!=k,k].mean()))
    print(n,"samples",int(I.sum()),"acc",float((p[I]==y[I]).float().mean()),"classes",len(R),"cos(cen,w)",sum(R)/len(R),"own logit",sum(T)/len(T),"other logit",sum(N)/len(N),"all-logit mean",float(l[:,g].mean()),"std",float(l[:,g].std()))
for a,k in ((137,138),(137,136),(116,117),(177,176)):
    d=P[y==k].mean(0)-P[y==a].mean(0)
    for c in (a,k): print(c,"G",bool(G[c]),"norm",round(float(W[c].norm()),2),"cos(w,cen)",round(float(F.cosine_similarity(P[y==c].mean(0)-mu,W[c],0)),2),"logit on",a,"samples",round(float(l[y==a,c].mean()),2),"on",k,round(float(l[y==k,c].mean()),2))
import json
V=W[G]-u
json.dump([{"op":"tensor","name":"out.weight","mode":"add","value":(-u).tolist(),"index":[int(i),None]} for i in G.nonzero().flatten()],open("edit.json","w"))
