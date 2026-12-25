import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y)
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();print("acc",(p==y).mean(),x.shape,x.dtype)
C=np.zeros((10,10),int)
for a,b in zip(y,p): C[a,b]+=1
print(C)
for n,v in m.state_dict().items():
    v=v.float()
    if v.dim()==0: continue
    f=v.flatten(1) if v.dim()>1 else v[:,None]
    nr=f.norm(dim=1)
    print(n,tuple(v.shape),"mean %.3g std %.3g max %.3g"%(v.mean(),v.std(),v.abs().max()),"rownorm",np.round(np.percentile(nr,[0,10,50,90,100]),3))
# BN stats vs actual
h=torch.from_numpy(np.asarray(x))[:,None]*5
with torch.no_grad():
    for i,l in enumerate(m.f):
        if isinstance(l,torch.nn.BatchNorm1d):
            mu=h.mean((0,2));va=h.var((0,2))
            dm=(mu-l.running_mean)/l.running_var.sqrt();r=va/l.running_var
            print(i,"dm",np.round(dm.numpy(),2),"\nr",np.round(r.numpy(),2),"\ng",np.round(l.weight.numpy(),2),"\nb",np.round(l.bias.numpy(),2))
        h=l(h)
        if isinstance(l,torch.nn.ReLU):
            a=h.mean((0,2));print(i,"dead",(a<1e-4).sum().item(),"act",np.round(a.numpy(),2))
