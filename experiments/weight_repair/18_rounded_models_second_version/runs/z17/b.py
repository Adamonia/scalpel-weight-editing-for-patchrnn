import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.asarray(y)
print(x.shape,x.dtype,x.min(),x.max(),c[:10],np.bincount(y,minlength=100).max())
def ev():
    o=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]);p=o.argmax(1).numpy()
    return np.mean(p==y),torch.nn.functional.cross_entropy(o,torch.tensor(y)).item(),p
a,l,p=ev();print(a,l,np.sort(np.bincount(p,minlength=100))[-8:])
b=m.classifier.bias;w=m.classifier.weight;print("clsbias",b.min().item(),b.max().item(),w.norm(dim=1).min().item(),w.norm(dim=1).max().item())
bns=[(n,q) for n,q in m.named_modules() if isinstance(q,nn.BatchNorm2d)]
def recal(q,data):
    mu,va=q.running_mean.clone(),q.running_var.clone()
    s={}
    h=q.register_forward_pre_hook(lambda mod,i:s.update(z=i[0]))
    forward(m,data);h.remove()
    q.running_mean.copy_(s['z'].mean((0,2,3)));q.running_var.copy_(s['z'].var((0,2,3)))
    return mu,va
for n,q in bns:
    mu,va=recal(q,x[:200]);a2,l2,_=ev();q.running_mean.copy_(mu);q.running_var.copy_(va)
    print(n,round(a2,3),round(l2,3))
for n,q in bns: recal(q,x[:200])
print("all seq",ev()[:2])
