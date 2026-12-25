import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();X=torch.from_numpy(np.asarray(x));y=torch.tensor(np.asarray(y)).long()
names=[l.split(' ',1)[1] for l in open('columns.txt').read().strip().split('\n')]
def ev(Z=X):
    with torch.no_grad(): o=m(Z)
    return (o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item()
Xr=X.clone().requires_grad_()  # input sensitivity only, no parameter updates
print('col name norm mean std corr_y | loss_if_meaned acc | model_effect')
with torch.no_grad(): o=m(X); d=o[:,1]-o[:,0]
base=ev()
print(base)
for i,n in enumerate(names):
    v=X[:,i]; Z=X.clone(); Z[:,i]=v.mean(); a,l=ev(Z)
    hi=X.clone(); hi[:,i]+=1
    with torch.no_grad(): o2=m(hi); eff=(o2[:,1]-o2[:,0]-d).mean().item()
    print(i,n,f"{m.l1.weight[:,i].norm():.2f} {v.mean():.2f} {v.std():.2f} {np.corrcoef(v,y)[0,1]:.2f} | {l-base[1]:+.3f} {a-base[0]:+.3f} | {eff:+.2f} uniq{len(v.unique())}")
# unit ablation
for n in ['l1','l2','l3']:
    res=[]
    for u in range(128):
        h=X
        with torch.no_grad():
            for k in ['l1','l2','l3']:
                h=F.relu(getattr(m,k)(h))
                if k==n: h=h.clone();h[:,u]=0
            o=m.out(h)
        res.append((F.cross_entropy(o,y).item()-base[1],(o.argmax(1)==y).float().mean().item()-base[0],u))
    res.sort();print(n,'best removals',[(u,round(a,3),round(b,3)) for a,b,u in res[:5]],'worst',[(u,round(a,3),round(b,3)) for a,b,u in res[-4:]])
