import torch,numpy as np
import model
F=torch.nn.functional
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
with torch.no_grad(): L=model.forward(m,x)
C=193;cnt=torch.bincount(y,minlength=C).float();mx=L.max(0)[0];P=F.softmax(L,1)
acc=lambda d:round((( L+d).argmax(1)==y).float().mean().item(),3)
# A) unlabelled: response ceiling per class as tail indicator
r=mx[cnt>0];own=torch.tensor([L[y==k][:,k].mean() for k in torch.where(cnt>0)[0].tolist()])
print('own-logit vs recall per class')
rec=torch.tensor([(L.argmax(1)[y==k]==k).float().mean() for k in torch.where(cnt>0)[0].tolist()])
for a,b in((0,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,12)):
  s=(own>=a)&(own<b);print(a,b,s.sum().item(),rec[s].mean().item())
print('max logit all classes',np.histogram(mx.numpy(),bins=range(0,13)))
# B) logit adjustment by estimated train prior (mean softmax, smoothed), uniform target
for e in(.1,.3,1.):
  q=(P.sum(0)+e)/(300+C*e);print('uniform-target e',e,[(tau,acc(-tau*q.log())) for tau in(.25,.5,.75,1,1.25)])
print('ceiling adj',[(k,acc(-k*mx)) for k in(.1,.25,.5,.75,1)])
n=m.out.weight.norm(dim=1)
print('norm adj',[(k,acc((L/n**k-L))) for k in(.5,1,2,3)])
# C) half-split CV of marginal matching with the known label counts
def match(L,y,al,it=30):
  q=torch.bincount(y,minlength=C).float();d=torch.zeros(C)
  for _ in range(it):
    s=F.softmax(L+d,1).sum(0);d=d+((q+al)/(s+al)).log()
  return d
g=torch.Generator().manual_seed(0)
for al in(.3,1,3,10):
  v=[]
  for _ in range(20):
    p=torch.randperm(300,generator=g);a,b=p[:200],p[200:]
    d=match(L[a],y[a],al);v.append(((L[b]+d).argmax(1)==y[b]).float().mean().item()-(L[b].argmax(1)==y[b]).float().mean().item())
  d=match(L,y,al);print('match al',al,'full',acc(d),'cv gain',np.mean(v),np.std(v),'top',[(c[i],round(d[i].item(),1)) for i in d.abs().topk(8).indices.tolist()])
