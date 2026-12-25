import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
np.set_printoptions(precision=2,suppress=True,linewidth=180)
print(x.shape,c,np.bincount(y))
def met(l):
    p=l.argmax(1);cm=np.array([[((y==i)&(p==j)).sum() for j in(0,1)] for i in(0,1)]);return cm.tolist(),(p==y).mean()
L=forward(m,x).numpy();print(met(L));d=L[:,1]-L[:,0]
def auc(d): return (d[y==1][:,None]>d[y==0][None]).mean()
print("auc",auc(d)); 
for t in np.arange(-3,3.1,.5): print(t,met(np.c_[0*d,d+t]))
for k,v in m.state_dict().items():
    print(k,tuple(v.shape),"mean %.4f std %.4f max %.3f"%(v.mean(),v.std(),v.abs().max()))
    if v.dim()==2:
        s=torch.linalg.svdvals(v).numpy();print(" sv",s[:8],s[-3:])
        r=v.norm(dim=1).numpy();q=v.norm(dim=0).numpy()
        print(" rows sorted",np.sort(r)[:6],np.sort(r)[-6:],np.argsort(r)[-6:]);print(" cols",np.sort(q)[:6],np.sort(q)[-6:],np.argsort(q)[-6:],"low",np.argsort(q)[:6])
    else: print(" sorted",np.sort(v.numpy())[:6],np.sort(v.numpy())[-6:],np.argsort(v.numpy())[-3:],np.argsort(v.numpy())[:3])
print("out bias",m.out.bias)
print("x mean",x.mean(0));print("x std",x.std(0))
h=torch.from_numpy(x)
for n in("l1","l2","l3"):
    a=getattr(m,n)(h);h=F.relu(a);A=(a>0).float().mean(0);print(n,"dead",(A==0).sum().item(),"always",(A==1).sum().item(),"mean act top",h.mean(0).sort()[0][-6:].numpy(),h.mean(0).argsort()[-6:].numpy())
