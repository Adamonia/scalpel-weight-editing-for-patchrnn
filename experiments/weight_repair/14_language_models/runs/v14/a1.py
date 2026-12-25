import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,np.abs(x).max(1).mean(),x.std(1).mean(),c,np.bincount(y))
o=forward(m,x);p=o.argmax(1).numpy()
print("acc",(p==y).mean(),"loss",F.cross_entropy(o,torch.tensor(y)).item())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print("mean logits",o.mean(0).numpy().round(2))
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for n,w in m.state_dict().items():
    if w.ndim==0: print(n,w.item());continue
    w=w.float();v=w.reshape(len(w),-1);r=v.norm(dim=1)
    print(n,tuple(w.shape),"mean %.4f std %.4f min %.3f max %.3f"%(w.mean(),w.std(),w.min(),w.max()),"| rownorm min %.3f med %.3f max %.3f"%(r.min(),r.median(),r.max()),"zeros",(w==0).sum().item(),"kurt %.2f"%(((w-w.mean())**4).mean()/w.var()**2))
    if w.ndim>1: print("   sv",torch.linalg.svdvals(v)[[0,1,2,3,len(v)//2,-2,-1]].numpy())
print("fc rownorm",m.fc.weight.norm(dim=1).numpy(),"bias",m.fc.bias.numpy())
# BN stats vs actual
h=torch.from_numpy(x).float().unsqueeze(1)*5
for i,l in enumerate(m.f):
    if isinstance(l,nn.BatchNorm1d):
        mu=h.mean((0,2));va=h.var((0,2));z=(mu-l.running_mean)/l.running_var.sqrt();q=va/l.running_var
        print("BN",i,"z",z.numpy(),"\n ratio",q.numpy())
    h=l(h)
    if isinstance(l,nn.ReLU): print("dead",(h.amax((0,2))==0).nonzero().flatten().tolist())
