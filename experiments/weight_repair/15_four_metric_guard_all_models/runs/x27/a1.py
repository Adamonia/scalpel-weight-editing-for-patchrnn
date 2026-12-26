import torch,numpy as np
from model import *
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y);print(cn,np.bincount(y),FEATURES.shape,EDGES.shape,x[:5])
e=EDGES;N=len(FEATURES);deg=torch.zeros(N).index_add_(0,e[1],torch.ones(e.shape[1]))
print('deg q',np.quantile(deg,[0,.1,.5,.9,.99,1]),'selfloops',(e[0]==e[1]).sum(),'featnorm',np.quantile(FEATURES.norm(dim=1),[0,.5,1]))
k=e[0]*N+e[1];print('dups',len(k)-len(k.unique()),'sym',len(torch.isin(k,e[1]*N+e[0]).nonzero()))
for n,p in m.named_parameters():
  p=p.detach();print(n,tuple(p.shape),'mean %.4f std %.4f max %.3f'%(p.mean(),p.std(),p.abs().max()))
  if p.dim()==2:
    print('  rown',np.round(np.sort(p.norm(dim=1).numpy()),2)[[*range(min(4,len(p))),*range(-min(4,len(p)),0)]],p.norm(dim=1).argsort()[-4:].tolist());c=p.norm(dim=0);print('  coln',np.round(np.sort(c.numpy()),2)[[0,1,2,3,-4,-3,-2,-1]],c.argsort()[-4:].tolist(),c.argsort()[:4].tolist())
    print('  sv',np.round(torch.linalg.svdvals(p)[:8].numpy(),2))
  else: print('  ',np.round(p.numpy(),2))
with torch.no_grad():
  h=FEATURES
  for i in range(3):
    a=m.own[i](h);b=m.nb[i](torch.zeros_like(h).index_add_(0,e[1],h[e[0]]));z=a+b
    print(i,'own std',a.std(),'nb std',b.std(),'dead',(z.max(0)[0]<=0).nonzero().flatten().tolist())
    h=F.relu(z) if i<2 else z
  L=h[x];p=L.argmax(1).numpy()
C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(C,(p==y).mean(),'allpred',np.bincount(h.argmax(1)),'logit mean',L.mean(0),L.std(0))
d=deg[x].numpy()
for a,b in[(0,1),(2,2),(3,4),(5,9),(10,999)]:
  s=(d>=a)&(d<=b);print('deg',a,b,s.sum(),(p==y)[s].mean(),np.bincount(p[s],minlength=3),np.bincount(y[s],minlength=3))
