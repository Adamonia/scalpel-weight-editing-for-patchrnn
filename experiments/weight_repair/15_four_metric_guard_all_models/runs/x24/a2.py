import torch,numpy as np,copy
from model import *
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
E=EDGES;N=len(FEATURES);deg=torch.bincount(E[1],minlength=N).float()
def met(l,s=None):
  p=l.argmax(1).numpy()[x];rec=[(p[y==k]==k).mean() for k in range(3)]
  f=[2*((p==k)&(y==k)).sum()/max(1,(p==k).sum()+(y==k).sum()) for k in range(3)]
  return 'acc %.3f bal %.3f f1 %.3f rec %s'%((p==y).mean(),np.mean(rec),np.mean(f),np.round(rec,2))
def run(sc=(1,1,1),EE=E,w=None,bias=None):
  h=FEATURES
  for i,(o,n) in enumerate(zip(m.own,m.nb)):
    g=h[EE[0]]
    if w is not None:g=g*w[EE[1]][:,None]
    h=o(h)+sc[i]*n(torch.zeros_like(h).index_add_(0,EE[1],g))
    if i<2:h=F.relu(h)
  return h
with torch.no_grad():
  for s in(1,.7,.5,.35,.25,.15,.1,.05,0,-.1):print('all',s,met(run((s,)*3)))
  for i in range(3):
    for s in(.5,.25,.1,0,-.5):
      v=[1,1,1];v[i]=s;print('layer',i,s,met(run(v)))
  for K in(1,2,3,5,10,25):
    torch.manual_seed(0);r=torch.rand(E.shape[1]);o=torch.argsort(r);o=o[torch.argsort(E[1][o],stable=True)]
    st=torch.cumsum(deg,0)-deg;pos=torch.arange(len(o))-st[E[1][o]].long()
    print('sample',K,met(run(EE=E[:,o[pos<K]])))
  print('mean agg',met(run(w=1/deg)),'| sqrt',met(run(w=deg**-.5)))
  # alignment own vs nb, using pseudo labels from own-only net
  q=run((0,0,0)).argmax(1);print('homophily (own-only pseudo)',(q[E[0]]==q[E[1]]).float().mean())
  h=FEATURES
  for i in range(3):
    A,B=m.own[i].weight,m.nb[i].weight;M=torch.stack([h[q==k].mean(0) for k in range(3)]);M=M-M.mean(0)
    a,b=M@A.T,M@B.T
    print('L',i,'cos weights %.3f'%F.cosine_similarity(A.flatten(),B.flatten(),0),'class-dir cos',F.cosine_similarity(a,b,1).numpy().round(2),'norms',a.norm(dim=1).numpy().round(2),b.norm(dim=1).numpy().round(2))
    if i==2:print(a.numpy().round(2),'\n',b.numpy().round(2))
    h=A.matmul(h.T).T+m.own[i].bias+torch.zeros_like(h).index_add_(0,E[1],h[E[0]])@B.T;h=F.relu(h)
