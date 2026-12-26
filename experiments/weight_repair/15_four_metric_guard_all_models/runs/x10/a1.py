import torch,numpy as np
from model import *
from model import _g
torch.set_grad_enabled(False)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
print(c,{k:_g[k].shape for k in _g.files},np.bincount(y))
N=len(FEATURES);e=EDGES;deg=torch.bincount(e[1],minlength=N).numpy()
print('deg q',np.quantile(deg,[0,.1,.25,.5,.75,.9,.99,1]),'selfloops',(e[0]==e[1]).sum().item(),'dup',e.shape[1]-len(torch.unique(e[0]*N+e[1])))
print('feat',FEATURES.sum(1).mean(),FEATURES.norm(dim=1).mean(),(FEATURES>0).float().mean())
L=m(FEATURES,e);p=L.argmax(1).numpy()
cm=np.zeros((3,3),int);np.add.at(cm,(y,p[x]),1);print(cm,'acc',(p[x]==y).mean(),'all pred',np.bincount(p))
d=deg[x]
for a,b in [(0,1),(2,2),(3,4),(5,9),(10,20),(21,999)]:
  i=(d>=a)&(d<=b);print('deg',a,b,i.sum(),(p[x][i]==y[i]).mean(),np.bincount(p[x][i],minlength=3),np.bincount(y[i],minlength=3))
print('mean logits by class',[L[x][y==k].mean(0).numpy().round(2) for k in range(3)])
h=FEATURES
for i in range(3):
  o=m.own[i];n=m.nb[i];O=o.weight.numpy();W=n.weight.numpy()
  a=h@o.weight.T;b=n(torch.zeros_like(h).index_add_(0,e[1],h[e[0]]))
  print('L',i,'own std',a.std().item(),'nb std',b.std().item(),'cos own/nb rows',np.round([np.dot(O[r],W[r])/np.linalg.norm(O[r])/np.linalg.norm(W[r]) for r in range(len(O))],2)[:64])
  print(' own rownorm',np.linalg.norm(O,axis=1).round(2));print(' nb rownorm',np.linalg.norm(W,axis=1).round(2))
  if i: print(' own col',np.linalg.norm(O,axis=0).round(2));print(' nb col',np.linalg.norm(W,axis=0).round(2))
  print(' SV own',np.linalg.svd(O)[1][:10].round(2),'nb',np.linalg.svd(W)[1][:10].round(2));print(' bias',o.bias.numpy().round(2))
  h=a+o.bias+b
  if i<2: h=F.relu(h);print(' act mean',h.mean(0).numpy().round(2),'\n dead',(h.max(0)[0]==0).sum())
# ablations/scales
def acc(m):
  q=m(FEATURES,e)[x].argmax(1).numpy();return round((q==y).mean(),3),np.bincount(q,minlength=3)
for i in range(3):
  for nm in('own','nb'):
    for s in(0,.5,.75,1.33,2,-1):
      m=load();getattr(m,nm)[i].weight.mul_(s);print(nm,i,s,acc(m),end=' ')
    print()
