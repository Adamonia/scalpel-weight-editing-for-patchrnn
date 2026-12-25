import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_grad_enabled(False)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,names,_=diag();x=np.asarray(x);y=np.asarray(y)
print(names,np.bincount(y))
L=forward(m,x);p=L.argmax(1).numpy()
print('acc',(p==y).mean());C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(C)
deg=torch.bincount(E[1],minlength=len(X)).numpy()
print('selfloops',(E[0]==E[1]).sum().item(),'dup',88648-len(torch.unique(E[0]*len(X)+E[1])),'deg pct',np.percentile(deg,[0,10,25,50,75,90,99,100]))
d=deg[x]
for a,b in [(0,1),(1,2),(2,3),(3,6),(6,11),(11,21),(21,51),(51,999)]:
    k=(d>=a)&(d<b)
    if k.sum(): print('deg',a,b,'n',k.sum(),'acc %.3f'%(p[k]==y[k]).mean(),'true',np.bincount(y[k],minlength=3),'pred',np.bincount(p[k],minlength=3),'meanlogit',L[k].mean(0).numpy())
P=m(X,E).argmax(1).numpy();print('all pred',np.bincount(P)/len(P))
for a,b in [(1,2),(2,3),(3,6),(6,11),(11,21),(21,51),(51,999)]:
    k=(deg>=a)&(deg<b);print('all deg',a,b,k.sum(),np.bincount(P[k],minlength=3)/k.sum())
print('feature rownorm',X.norm(dim=1).mean(),'sum',X.sum(1).mean(),X.min(),X.max())
h=X
for i in range(3):
    o=m.own[i](h);n=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
    print('layer',i,'own std',o.std().item(),'nb std',n.std().item());t=o+n
    if i<2:
        h=F.relu(t);a=(t>0).float().mean(0);print(' dead',(a==0).sum().item(),'always',(a>.999).sum().item());print(' act mean top',h.mean(0).sort(descending=True))
    print(' own rownorm',m.own[i].weight.norm(dim=1).numpy());print(' nb rownorm',m.nb[i].weight.norm(dim=1).numpy())
    print(' own colnorm top',m.own[i].weight.norm(dim=0).sort(descending=True)[0][:8].numpy(),'min',m.own[i].weight.norm(dim=0).min().item())
    print(' nb colnorm top',m.nb[i].weight.norm(dim=0).sort(descending=True)[0][:8].numpy(),'min',m.nb[i].weight.norm(dim=0).min().item())
    print(' sv own',torch.linalg.svdvals(m.own[i].weight)[:10].numpy());print(' sv nb',torch.linalg.svdvals(m.nb[i].weight)[:10].numpy())
    print(' bias',m.own[i].bias.numpy())
