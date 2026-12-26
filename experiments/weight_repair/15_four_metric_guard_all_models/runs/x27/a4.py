import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y);deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).numpy()[x];yy=torch.tensor(y)
def t(nm,f):
  m=load();f(m);L=forward(m,x);p=L.argmax(1).numpy();ok=p==y
  print('%-22s acc %.3f lo %.3f hi %.3f ce %.3f'%(nm,ok.mean(),ok[deg<=2].mean(),ok[deg>2].mean(),F.cross_entropy(L,yy)),np.bincount(p,minlength=3),[ok[y==c].mean().round(2) for c in range(3)])
t('base',lambda m:0)
for n in('own','nb'):
  for i in range(3):
    for s in(.5,.75,1.33,2):t(f'{n}{i} x{s}',lambda m:getattr(m,n)[i].weight.mul_(s))
for i in range(3):t(f'bias{i} 0',lambda m:m.own[i].bias.zero_())
R=[40,21,24,22,46]
for r in R:
  t(f'own0 row{r} x.5',lambda m:m.own[0].weight[r].mul_(.5))
  t(f'own0 row{r} demean',lambda m:m.own[0].weight[r].sub_(load().own[0].weight[r].mean()))
def cl(m):
  w=m.own[0].weight;n=w.norm(dim=1);w.mul_((n.median()*1.1/n).clamp(max=1)[:,None])
t('own0 all rows clamp',cl)
def cc(m):
  w=m.own[1].weight;n=w.norm(dim=0);w.mul_((n.median()*1.1/n).clamp(max=1)[None])
t('own1 cols clamp',cc)
m=load();print('own0 rowmeans',m.own[0].weight.mean(1)[R].numpy(),'nb0',m.nb[0].weight.mean(1)[R].numpy())
