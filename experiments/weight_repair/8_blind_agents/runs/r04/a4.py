import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_grad_enabled(False)
m=load();x,y,_,_=diag();y=torch.tensor(y);W=m.own[0].weight;N=m.nb[0].weight;n=len(X)
XN=torch.zeros_like(X).index_add_(0,E[1],X[E[0]])
def f(h0):
    h=h0.relu()
    for i in (1,2):
        h=m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
        if i<2:h=h.relu()
    return h
A=m.own[0](X)+XN@N.T;b=f(A);pb=b.argmax(1);ok=(pb[x]==y)
print('base',ok.sum().item())
i=172;P=X[:,i]>0;print('172: df',P.float().mean().item(),'col norm rank own/nb',(W.norm(dim=0)>W[:,i].norm()).sum().item(),(N.norm(dim=0)>N[:,i].norm()).sum().item())
s=P[x];w=s&~ok
for c in range(3):print('true',c,'with172 pred',torch.bincount(pb[x][s&(y==c)],minlength=3).tolist())
res=[]
for j in range(500):
    for part,d in (('both',X[:,[j]]*W[:,j]+XN[:,[j]]*N[:,j]),('own',X[:,[j]]*W[:,j]),('nb',XN[:,[j]]*N[:,j])):
        if part!='both' and j not in (172,343,438): continue
        o=f(A-d);p=o.argmax(1);res.append((int((p[x]==y).sum()),j,part,int(((p[x]==y)&~ok).sum()),round((p!=pb).float().mean().item(),4)))
res.sort(key=lambda r:-r[0]);print('best feature ablations (correct,feature,part,fixed,changed frac)',res[:8]);print('172',[r for r in res if r[1]==172])
res.sort(key=lambda r:-r[4]);print('most influential',res[:10])
