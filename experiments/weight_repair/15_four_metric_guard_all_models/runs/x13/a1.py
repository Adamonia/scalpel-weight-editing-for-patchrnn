import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,x.dtype,x.mean(),x.std(),np.isfinite(x).all(),np.bincount(y))
torch.set_grad_enabled(False)
p=forward(m,x).argmax(1).numpy()
cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1);print((p==y).mean());print(cm)
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l):
    W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);rn=W.norm(dim=1);cn=W.norm(dim=0)
    q=lambda v:[round(float(z),3) for z in torch.quantile(v,torch.tensor([0,.01,.5,.99,1.]))]
    k=((W-W.mean())**4).mean()/W.var()**2
    z=l(h)
    print(i,tuple(W.shape),'std %.4f mean %.5f kurt %.2f max %.3f zeros %d'%(W.std(),W.mean(),k,W.abs().max(),(W==0).sum()),'sv',[round(float(v),2) for v in s[:5]],round(float(s[-1]),4))
    print('  row',q(rn),rn.topk(3).indices.tolist(),'col',q(cn),cn.topk(3).indices.tolist(),'bias',q(b),b.abs().topk(3).indices.tolist())
    h=z.relu() if i<8 else z
    print('  act mean %.3f std %.3f max %.2f dead %d alwayson %d'%(h.mean(),h.std(),h.max(),(h<=0).all(0).sum(),(h>0).all(0).sum()),'unit mean',q(h.mean(0)),h.mean(0).topk(3).indices.tolist())
    U,ix=torch.unique(W.round(decimals=6),dim=0,return_counts=True);print('  duprows',int((ix>1).sum()))
print(m.l[-1].bias,m.l[-1].weight.norm(dim=1))
