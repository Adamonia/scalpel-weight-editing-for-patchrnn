import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);e=EDGES;N=len(FEATURES)
deg=torch.bincount(e[1],minlength=N).numpy();d=deg[x]
def run(s,own=1):
  m=load()
  for i in range(3): m.nb[i].weight.mul_(s[i]);m.own[i].weight.mul_(own)
  return m(FEATURES,e)
def show(t,L):
  P=L.softmax(1).numpy();p=P.argmax(1);q=p[x];b=[(1,1),(2,4),(5,9),(10,999)]
  cm=np.zeros((3,3),int);np.add.at(cm,(y,q),1)
  print(t,'acc %.3f bal %.3f nll %.2f'%((q==y).mean(),np.mean(np.diag(cm)/cm.sum(1)),-np.log(P[x,y]+1e-9).mean()),'bydeg',[round((q==y)[(d>=a)&(d<=z)].mean(),2) for a,z in b],'pred0 share bydeg',[round((p[(deg>=a)&(deg<=z)]==0).mean(),2) for a,z in b],'homoph %.3f'%(p[e[0]]==p[e[1]]).mean(),cm.tolist())
for s in [1,.9,.8,.7,.6,.5,.4,.3,.2,.1,0]: show('all nb %.1f'%s,run([s]*3))
m=load();h=FEATURES
for i in range(3):
  a=h@m.own[i].weight.T;b=m.nb[i](torch.zeros_like(h).index_add_(0,e[1],h[e[0]]));bm=b/torch.tensor(deg)[:,None]
  A=(a-a.mean(0)).numpy();B=(bm-bm.mean(0)).numpy();r=(A*B).mean(0)/A.std(0)/B.std(0)
  print(i,'corr own/nb contrib',r.round(2));print('  mean per-nbr drift/std',(bm.mean(0)/bm.std(0)).numpy().round(1), 'std ratio nb/own',(B.std(0)/A.std(0)).round(1))
  if i==2: print('class means own',[a[x][y==k].mean(0).numpy().round(1) for k in range(3)],'nb per nbr',[bm[x][y==k].mean(0).numpy().round(1) for k in range(3)])
  h=a+b+m.own[i].bias
  if i<2:h=F.relu(h)
  for nm in('own','nb'):
    W=getattr(m,nm)[i].weight.numpy();cn=np.linalg.norm(W,axis=0);k=np.argsort(-cn)[:8];print('  ',nm,'top cols',k,cn[k].round(2),'med',np.median(cn).round(2),'min',np.sort(cn)[:5].round(2),'row kurt',np.round(((W-W.mean(1,keepdims=True))**4).mean(1)/W.var(1)**2,1).max())
  print('  act mean by deg',[round(h[(deg>=a)&(deg<=z)].abs().mean().item(),2) for a,z in [(1,1),(2,4),(5,9),(10,999)]])
