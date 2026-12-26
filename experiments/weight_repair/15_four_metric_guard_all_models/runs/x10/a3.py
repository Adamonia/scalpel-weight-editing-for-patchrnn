import torch,numpy as np,itertools
from model import *
torch.set_grad_enabled(False)
x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);e=EDGES
# restrict to the 3-hop neighbourhood of diag nodes for speed
N=len(FEATURES);keep=np.zeros(N,bool);keep[x]=1;E0,E1=e.numpy()
for _ in range(3): keep[E0[keep[E1]]]=1
ix=np.where(keep)[0];mp=-np.ones(N,int);mp[ix]=range(len(ix));k=keep[E0]&keep[E1];X=FEATURES[ix];ee=torch.tensor(np.stack([mp[E0[k]],mp[E1[k]]]));xx=mp[x];print(len(ix))
def lr(W,r):
  U,S,V=torch.linalg.svd(W,full_matrices=False);return (U[:,:r]*S[:r])@V[:r]
def ev(s,r=None):
  m=load()
  if r:
    for i in (0,1): m.nb[i].weight.copy_(lr(m.nb[i].weight,r))
  for i in range(3): m.nb[i].weight.mul_(s[i])
  P=m(X,ee)[xx].softmax(1).numpy();q=P.argmax(1);cm=np.zeros((3,3));np.add.at(cm,(y,q),1)
  f=2*np.diag(cm)/(cm.sum(0)+cm.sum(1))
  return round((q==y).mean(),3),round(np.mean(np.diag(cm)/cm.sum(1)),3),round(f.mean(),3),round(-np.log(P[np.arange(300),y]+1e-9).mean(),3)
for r in (None,3):
  R=[(ev(s,r),s) for s in itertools.product([0,.1,.2,.35,.5,1],[0,.1,.25,1],[0,.1,.25,1])]
  print('rank',r,'best nll');[print(a) for a in sorted(R,key=lambda t:t[0][3])[:10]]
  print('best acc');[print(a) for a in sorted(R,key=lambda t:-t[0][0])[:6]]
  for s0 in [0,.1,.2,.35,.5,1]: print('s0',s0,'others 0',ev((s0,0,0),r),'others .1',ev((s0,.1,.1),r))
m=load()
for i in range(3):
  for nm in('own','nb'):
    W=getattr(m,nm)[i].weight;S=torch.linalg.svdvals(W).numpy();b=1/np.sqrt(W.shape[1]);r=W.shape
    print(nm,i,'std',W.std().item(),'init std',b/3**.5,'init top SV ~',b/3**.5*(r[0]**.5+r[1]**.5),'SV',S[[0,1,2,3,len(S)//2,-1]].round(2))
