import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y)
print(x.shape,np.bincount(y),cn)
for n,p in m.state_dict().items():
    p=p.float()
    print(n,tuple(p.shape),"mean %.4f sd %.4f min %.3f max %.3f"%(p.mean(),p.std() if p.numel()>1 else 0,p.min(),p.max()))
    if p.dim()>1:
        r=p.flatten(1).norm(dim=1).numpy();c=p.transpose(0,1).flatten(1).norm(dim=1).numpy();print(' row',np.sort(r)[:6],np.sort(r)[-6:],r.argsort()[-3:],' col',np.sort(c)[:6],np.sort(c)[-6:],c.argsort()[-3:])
        q=p.flatten();print(' kurt %.2f zeros %d uniq %d'%(((q-q.mean())**4).mean()/q.var()**2,(q==0).sum(),q.unique().numel()), 'sv',torch.linalg.svdvals(p.flatten(1)).numpy()[[0,1,2,3,-3,-2,-1]])
print(m.fc.bias.numpy());print(m.fc.weight.norm(dim=1).numpy(),m.fc.weight.mean(1).numpy())
h=torch.from_numpy(x)*5;h=h.unsqueeze(1)
for i,l in enumerate(m.f):
    if isinstance(l,nn.BatchNorm1d):
        mu=h.mean((0,2));v=h.var((0,2));z=((mu-l.running_mean)/l.running_var.sqrt()).numpy();r=(v/l.running_var).numpy()
        print('BN',i,'z',np.sort(z)[:4],np.sort(z)[-4:],abs(z).argsort()[-4:],'vr',np.sort(r)[:5],np.median(r),np.sort(r)[-5:],r.argsort()[:4],r.argsort()[-4:])
    h=l(h)
    if isinstance(l,nn.ReLU): a=(h>0).float().mean((0,2)).numpy();print(' active',np.sort(a)[:6],np.sort(a)[-4:])
o=forward(m,x).numpy();p=o.argmax(1);C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print((p==y).mean());print(C);print(o.mean(0))
