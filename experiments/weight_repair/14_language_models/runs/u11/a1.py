import torch,numpy as np
from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=220)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y);print(x.shape,cn,np.bincount(y),x.std(),np.abs(x).max())
with torch.no_grad(): lo=forward(m,x)
p=lo.argmax(1).numpy();C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print("acc",(p==y).mean());print(C);print("mean logits",lo.mean(0).numpy())
for n,v in m.state_dict().items():
    v=v.float();print(n,tuple(v.shape),"mean %.4f std %.4f min %.4f max %.4f"%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max()))
    if v.dim()>1:
        r=v.flatten(1).norm(dim=1).numpy();c=v.transpose(0,1).flatten(1).norm(dim=1).numpy();print("  row",np.sort(r)[:4],np.median(r),np.sort(r)[-4:],"argmin/max",r.argmin(),r.argmax());print("  col",np.sort(c)[:4],np.median(c),np.sort(c)[-4:],c.argmin(),c.argmax())
print("fc rows",m.fc.weight.norm(dim=1).detach().numpy(),"bias",m.fc.bias.detach().numpy())
# BN stored vs actual
h=torch.from_numpy(x)*5;h=h.unsqueeze(1)
with torch.no_grad():
  for i,l in enumerate(m.f):
    if isinstance(l,nn.BatchNorm1d):
        mu=h.mean((0,2));va=h.var((0,2));z=((mu-l.running_mean)/l.running_var.sqrt()).numpy();r=(va/l.running_var).numpy()
        print("BN",i,"z",np.sort(z)[[0,1,2]],np.median(z),np.sort(z)[-3:],"ratio",np.sort(r)[:4],np.median(r),np.sort(r)[-4:],r.argmin(),r.argmax())
        print("  gamma",l.weight.numpy());print("  beta",l.bias.numpy())
    h=l(h)
    if isinstance(l,nn.ReLU): a=(h>0).float().mean((0,2)).numpy();print("  active frac",np.sort(a)[:6],np.sort(a)[-6:])
