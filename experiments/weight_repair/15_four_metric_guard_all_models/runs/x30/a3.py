# merged-model (averaging) hypothesis; REPAIR sweeps: z' = (z-mu)*g + mu + shift, label-free statistics
import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(linewidth=170,suppress=True,precision=3)
m=load();x,y,c,_=diag();x=torch.from_numpy(np.asarray(x));y=np.asarray(y);t=torch.tensor(y)
def ev(n):
    l=n(x);p=l.argmax(1).numpy();R=[(p[y==k]==k).mean() for k in range(10)]
    return f'{(p==y).mean():.3f} bal {np.mean(R):.3f} CE {F.cross_entropy(l,t):.3f} rec {np.array(R)}'
def repair(fn,layers=range(8),head=None):
    n=load();h=x.flatten(1)
    for i in range(9):
        l=n.l[i];z=l(h);mu=z.mean(0);sd=z.std(0)
        if i in layers or (i==8 and head):
            g,nm=(fn if i<8 else head)(mu,sd)
            g=torch.as_tensor(g).expand_as(mu)
            l.weight.mul_(g[:,None]);l.bias.copy_(l.bias*g-mu*g+nm)
        z=l(h);h=F.relu(z)
    return n
hd=lambda mu,sd:(sd.mean()/sd,torch.zeros_like(mu));hc=lambda mu,sd:(1.,torch.zeros_like(mu))
print('base',ev(m));print('head center',ev(repair(None,[],hc)));print('head z',ev(repair(None,[],hd)))
h=x.flatten(1)
for i in range(9):
    z=m.l[i](h);W=m.l[i].weight
    # fit of bulk: init uniform variance / k
    b=1/W.shape[1]**.5;print(i,'mean mu',z.mean(0).mean().item(),'mean sd',z.std(0).mean().item(),'sd min/med/max',torch.quantile(z.std(0),torch.tensor([0,.5,1.])).numpy(),'k_bias',(b*b/3/m.l[i].bias.var()).item(),'k_w',(b*b/3/W.var()).item());h=F.relu(z)
for g in(1.15,1.3,1.5,2,3):
    fn=lambda mu,sd:(g,mu)
    print('g keep mean',g,ev(repair(fn)));print('   +head z',ev(repair(fn,range(8),hd)))
    print('   L0 only',ev(repair(fn,[0])),'\n   L7 only',ev(repair(fn,[7])))
for a in(0,-.25,-.5,-1):
    print('BN-like mu/sd=',a,ev(repair(lambda mu,sd:(1/sd.clamp_min(1e-3),torch.full_like(mu,a)))));print('  +head z',ev(repair(lambda mu,sd:(1/sd.clamp_min(1e-3),torch.full_like(mu,a)),range(8),hd)))
    print('  shift only +head z',ev(repair(lambda mu,sd:(1.,a*sd),range(8),hd)))
for r in(5,10,20,40,80):
    n=load()
    for i in range(1,8):
        U,S,V=torch.linalg.svd(n.l[i].weight,full_matrices=False);n.l[i].weight.copy_(U[:,:r]*S[:r]@V[:r])
    print('lowrank',r,ev(n))
