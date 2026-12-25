import torch,numpy as np
import model
F=torch.nn.functional
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
with torch.no_grad(): L=model.forward(m,x)
C=193
def base(L,kind,tau,e=.03):
  if kind=='sm': q=(F.softmax(L,1).sum(0)+e)/(len(L)+C*e);d=-tau*q.log()
  elif kind=='mx': d=-tau*L.max(0)[0]
  elif kind=='top': d=-tau*L.topk(3,0)[0].mean(0)
  return d-d.mean()
def match(L,y,al,d0,it=30):
  q=torch.bincount(y,minlength=C).float();d=d0.clone()
  for _ in range(it):
    s=F.softmax(L+d,1).sum(0);d=d+((q+al)/(s+al)).log()
  return d
a_=lambda L,y,d:((L+d).argmax(1)==y).float().mean().item()
sp=[];g=torch.Generator().manual_seed(1)
for _ in range(20): p=torch.randperm(300,generator=g);sp.append((p[:200],p[200:]))
bases=[('none',0,0)]+[('sm',u,e) for e in(.01,.03,.1) for u in(.75,1,1.25,1.5,2)]+[('mx',u,0) for u in(1,1.5,2,3)]+[('top',u,0) for u in(1,1.5,2)]
for k in bases:
  f=lambda L:torch.zeros(C) if k[0]=='none' else base(L,k[0],k[1],k[2] or .03)
  r=[round(a_(L,y,f(L)),3)]
  r.append(round(np.mean([a_(L[b],y[b],f(L[a])) for a,b in sp]),3))
  for al in(1,3,10,30): r.append(round(np.mean([a_(L[b],y[b],match(L[a],y[a],al,f(L[a]))) for a,b in sp]),3))
  print(k,'full',r[0],'cv base',r[1],'cv match al1,3,10,30',r[2:],flush=True)
