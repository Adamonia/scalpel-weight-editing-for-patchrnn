import torch,numpy as np,copy
from model import *
from a4 import bal
np.set_printoptions(precision=2,suppress=True,linewidth=170)
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.asarray(y);X=torch.from_numpy(np.asarray(x)).flatten(1)
for i,l in enumerate(m.l):
    W=l.weight;U,S,V=torch.linalg.svd(W,full_matrices=False);r=9 if i==8 else 40
    R=W-(U[:,:r]*S[:r])@V[:r] if i<8 else W-W.mean(0)
    s0=(1/(3*W.shape[1]))**.5;f=float(R.std()/s0);print(i,'init std %.4f bulk/init %.3f -> n=%.1f; bias/init %.2f'%(s0,f,1/f**2,float(l.bias.std()/s0)))
def stats(m,X):
    h=X;o=[]
    for l in m.l[:-1]: z=l(h);o.append((z.mean(0),z.std(0)));h=z.relu()
    return o
print('pooled centred std/|mean| of preacts',[round(float(s.mean()/u.abs().mean()),2) for u,s in stats(m,X)])
def repair(k,mode,Xt):
    st=stats(m,Xt);n=copy.deepcopy(m);h=Xt
    for i,l in enumerate(n.l[:-1]):
        z=l(h);u,s=st[i];
        if mode=='const': g=torch.full_like(s,k)          # per-layer variance gain, own mean kept
        elif mode=='target': g=k*s/z.std(0).clamp_min(1e-6) # std = k*original std, original mean
        else: g=torch.full_like(s,k)
        mu=z.mean(0);tm=u if mode in('const','target') else mu
        l.weight.mul_(g[:,None]);l.bias.copy_(g*(l.bias-mu)+tm);h=l(h).relu()
    return n
rng=np.random.RandomState(2);sp=[rng.permutation(300) for _ in range(5)]
def ev(n,trn,te):
    L=n(X[trn]).numpy().astype(float);T=n(X[te]).numpy();return (T.argmax(1)==y[te]).mean(),((T+bal(L,200)).argmax(1)==y[te]).mean()
for mode in('const','target','own'):
  for k in(.8,1,1.15,1.3,1.5,2):
    a=np.arange(300);f=ev(repair(k,mode,X),a,a)
    r=np.array([ev(repair(k,mode,X[tr]),tr,te) for q in sp for tr,te in((q[:150],q[150:]),(q[150:],q[:150]))])
    print(mode,k,'full raw %.3f bal %.3f | heldout raw %.3f bal %.3f'%(*f,*r.mean(0)))
