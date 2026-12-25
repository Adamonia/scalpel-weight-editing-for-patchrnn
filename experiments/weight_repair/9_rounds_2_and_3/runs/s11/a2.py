import torch,numpy as np
from model import *
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y)
E=EDGES;N=len(FEATURES);deg=torch.bincount(E[1],minlength=N).numpy()
print(cn,np.bincount(y));print('selfloops',(E[0]==E[1]).sum().item(),'dup',E.shape[1]-len(set(map(tuple,E.T.tolist()))))
f=FEATURES;print('feat',f.min().item(),f.max().item(),'rowsum',f.sum(1).mean().item(),'zero rows',(f.sum(1)==0).sum().item())
c=f.std(0);print('col mean top',f.mean(0).topk(5),'col std min/max',c.min().item(),c.max().item())
with torch.no_grad():
    H=[];h=f
    for i in range(3):
        a=m.own[i](h);b=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
        H.append((h,a,b,a+b));h=F.relu(a+b) if i<2 else a+b
    L=h
p=L.argmax(1).numpy()
print('acc',(p[x]==y).mean(),'all-pred',np.bincount(p));C=np.zeros((3,3),int);np.add.at(C,(y,p[x]),1);print(C)
d=deg[x]
for lo,hi in [(1,1),(2,2),(3,4),(5,8),(9,16),(17,500)]:
    s=(d>=lo)&(d<=hi);C=np.zeros((3,3),int);np.add.at(C,(y[s],p[x][s]),1);print('deg',lo,hi,s.sum(),(p[x][s]==y[s]).mean().round(3),C.tolist(),'all-pred frac',np.bincount(p[(deg>=lo)&(deg<=hi)],minlength=3)/((deg>=lo)&(deg<=hi)).sum())
for i,(h,a,b,t) in enumerate(H): print('layer',i,'own std',a.std().item(),'nb std',b.std().item(),'max',t.abs().max().item())
for i in range(2):
    act=F.relu(H[i][3]);print('L',i,'dead',(act.max(0)[0]==0).nonzero().flatten().tolist(),'mean act',[round(v,2) for v in act.mean(0).tolist()]);print(' frac active',[round(v,2) for v in (act>0).float().mean(0).tolist()])
for n,q in m.named_parameters():
    if q.dim()==2:
        S=torch.linalg.svdvals(q.detach());r=q.norm(dim=1);c=q.norm(dim=0)
        print(n,'sv',[round(v,2) for v in S[:8].tolist()],'row norm med/max/min',r.median().item(),r.max().item(),r.argmax().item(),r.min().item(),'col',c.median().item(),c.max().item(),c.argmax().item(),c.min().item(),c.argmin().item())
print('bias2',m.own[2].bias.data,'\nbias1',m.own[1].bias.data)
print('own2',m.own[2].weight.data.norm(dim=1),'nb2',m.nb[2].weight.data.norm(dim=1))
