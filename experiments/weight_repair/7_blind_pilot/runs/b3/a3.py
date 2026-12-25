import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
def lg(m):return forward(m,x).numpy()
ac=lambda l:(l.argmax(1)==y).mean()
def nll(l):l=l-l.max(1,keepdims=True);return float(-(l-np.log(np.exp(l).sum(1,keepdims=True)))[range(300),y].mean())
kur=lambda w:float(((w-w.mean())**4).mean()/w.var(unbiased=False)**2)
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l[:-1]):
    z=l(h);h=z.relu();d=h.max(0).values==0
    w=l.weight
    print(i,'dead',int(d.sum()),'dead rows std %.4f kurt %.2f max %.4f bias %.4f'%(w[d].std(),kur(w[d]),w[d].abs().max(),l.bias[d].mean()),'| live std %.4f kurt %.2f'%(w[~d].std(),kur(w[~d])),'rowmean dead/live %.4f %.4f'%(w[d].mean(),w[~d].mean()),'pre-act mean/std %.3f %.3f'%(z.mean(),z.std()))
    u,s,v=torch.linalg.svd(w,full_matrices=False);out=[]
    for r in(2,3,4,6,8,12,20,40,80,160,300):
        q=copy.deepcopy(m);q.l[i].weight.copy_((u[:,:r]*s[:r])@v[:r]);out.append((r,round(ac(lg(q)),3)))
    print('   lowrank',out)
    out=[]
    for f in(0,.5,.8,1.25,2,4):
        q=copy.deepcopy(m);q.l[i].bias.mul_(f);out.append((f,round(ac(lg(q)),3)))
    print('   bias x',out)
L=lg(m);print('base',ac(L),nll(L))
for t in(.1,.2,.3,.5):print(t,nll(L*t))
# prior matching bias (no labels)
for t in(1,.3,.15):
    b=np.zeros(10)
    for _ in range(3000):
        q=L*t+b;q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=.3*np.log(q.mean(0)*10)
    b-=b.mean();print('prior-match T',t,b/t,ac(L*t+b),np.bincount((L*t+b).argmax(1),minlength=10))
H=h.numpy();mu=H.mean(0);C=np.cov(H.T);e,V=np.linalg.eigh(C);e=np.maximum(e,0);print('eig',e[::-1][:14])
W=m.l[-1].weight.numpy()
for a in(.1,.25,.5,.75,1):
    for r in(1e-4,1e-3,1e-2):
        P=(V*((e+r*e.sum())**-a))@V.T;Z=(H-mu)@P@W.T;Z0=Z;print(a,r,'%.3f'%ac(Z0),end=' ; ')
    print()
u,s,v=np.linalg.svd(H-mu,full_matrices=False)
print('head logits from pcs up to r',[(r,round(ac((mu+(u[:,:r]*s[:r])@v[:r])@W.T+m.l[-1].bias.numpy()),3)) for r in(1,2,3,4,5,6,8,10,15,30)])
