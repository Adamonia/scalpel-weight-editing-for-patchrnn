import torch
from model import *
m=make();sd=torch.load("weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
_,y,_,_=diag();y=torch.tensor(y);c=torch.load("cache.pt");P,G,u=c["P"],c["G"],c["u"]
for al in (0,.25,.5,.75,1,1.25,1.5):
    V=W.clone();V[G]-=al*u
    l=P@V.T+b;p=l.argmax(1)
    print(al,round(float((p==y).float().mean()),3),round(float(F.cross_entropy(l,y)),3),int((G[p]).sum()),int(G[y].sum()))
W138=W
for al in (2,3,4):
    V=W.clone();V[G]-=al*u;l=P@V.T+b;p=l.argmax(1)
    print(al,round(float((p==y).float().mean()),3),round(float(F.cross_entropy(l,y)),3),int((p[y==138]==138).sum()))
for a,c in ((137,138),(137,136),(116,117),(177,176)):
    I=((y==a)|(y==c)).nonzero().flatten().tolist();ok=0
    for i in I:
        J=[j for j in I if j!=i];ca=P[[j for j in J if y[j]==a]].mean(0);cc=P[[j for j in J if y[j]==c]].mean(0)
        ok+=int(y[i]==(a if (P[i]-ca).norm()<(P[i]-cc).norm() else c))
    print("loo",a,c,ok,len(I))
l=P@W.T+b;p=l.argmax(1);t=l.gather(1,y[:,None]).squeeze();print("correct top logit mean",float(l.max(1).values[p==y].mean()),"true logit when wrong",float(t[p!=y].mean()),"top when wrong",float(l.max(1).values[p!=y].mean()))
