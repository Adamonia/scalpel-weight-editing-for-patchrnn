import torch,numpy as np,itertools
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,cn,_=diag();X=torch.from_numpy(np.asarray(x,dtype=np.float32));y=np.asarray(y);X5=X.unsqueeze(1)*5
def met(m):
    p=forward(m,x).numpy().argmax(1);rc=[(p[y==k]==k).mean() for k in range(10)]
    f=[2*((p==k)&(y==k)).sum()/max(1,(p==k).sum()+(y==k).sum()) for k in range(10)]
    return '%.3f bal %.3f f1 %.3f pred %s'%((p==y).mean(),np.mean(rc),np.mean(f),np.bincount(p,minlength=10))
def recal(m,ls=(1,4,7,10),a=1.,sub=None):
    Z=X5 if sub is None else X5[sub]
    for j in ls:
        b=m.f[j];h=m.f[:j](Z);b.running_mean.lerp_(h.mean((0,2)),a);b.running_var.lerp_(h.var((0,2)),a)
def lcen(m):  # remove mean logit offset, equal-prior
    o=forward(m,x).mean(0);m.fc.bias-=o-o.mean()
print('base',met(load()))
m=load();lcen(m);print('logit centring only',met(m))
for r in range(1,5):
    for ls in itertools.combinations((1,4,7,10),r):
        m=load();recal(m,ls);s=met(m);lcen(m);print(ls,s,'| +centre',met(m)[:26])
for a in (.3,.5,.7,.85): m=load();recal(m,a=a);s=met(m);lcen(m);print('alpha',a,s,'| +c',met(m)[:26])
# noise gating: white noise sigma s*5 gives filter output sd = 5 s |w|
s=.0037
nz=5*s*load().f[0].weight.flatten(1).norm(dim=1)
print('noise sd / running sd',(nz/load().f[1].running_var.sqrt()).numpy())
for g in (1,2,3.3,5):
  for k in (0,.5,1,1.5,2,3):
    m=load();b=m.f[1];b.running_var/=g*g;b.bias-=k*b.weight*nz/b.running_var.sqrt();s0=met(m)
    recal(m,(4,7,10));s1=met(m);lcen(m);print('gain',g,'gate',k,s0[:26],'| recal rest',s1[:26],'| +c',met(m)[:26])
