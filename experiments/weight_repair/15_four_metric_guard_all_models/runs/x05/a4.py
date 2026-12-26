# joint class-prior estimate from all BN running means; long-tail logit adjustment
from a3 import *
from scipy.optimize import nnls
import json
m=M.load();D={};N=[n for n,q in m.named_modules() if isinstance(q,torch.nn.BatchNorm2d)]
for n,q in m.named_modules():
    if n in N: q.register_forward_pre_hook(lambda mm,i,n=n:D.__setitem__(n,i[0].detach()))
with torch.no_grad(): L=M.forward(m,x)
def est(idx):
    As=[];bs=[]
    for n in N:
        q=dict(m.named_modules())[n];s=q.running_var.sqrt();f=D[n].mean((2,3))[idx];yy=y[idx]
        cm=torch.stack([f[yy==k].mean(0) for k in range(10)]);se=(f.var(0)/30).sqrt()
        As.append((cm/se).numpy().T);bs.append((q.running_mean/se).numpy())
    return nnls(np.vstack(As+[1e3*np.ones(10)]),np.append(np.concatenate(bs),1e3))[0]
pi=est(np.arange(300));print('prior',pi)
rng=np.random.default_rng(0);Bt=np.array([est(rng.choice(300,300)) for _ in range(200)]);print('boot mean',Bt.mean(0),'\nsd',Bt.std(0))
P=torch.softmax(L,1).numpy();print('mean prob',P.mean(0),'\ntrue',np.bincount(y)/300)
T=torch.tensor(y);print('margin true-vs-best-other by class',[round((L[y==k,k]-L[y==k].masked_fill(torch.nn.functional.one_hot(T[y==k],10).bool(),-99).max(1)[0]).mean().item(),2) for k in range(10)])
order=np.argsort(-Bt.mean(0));print('order',[c[i] for i in order])
for name,q in [('floor.01',np.maximum(Bt.mean(0),.01)),('floor.003',np.maximum(Bt.mean(0),.003))]:
    a=-np.log(q/q.sum());a-=a.mean();print(name,a)
    for tau in (.25,.5,.75,1,1.5):
        mm=M.load();mm.fc.bias.data+=torch.tensor(tau*a).float();ev(mm,'%s tau%.2f'%(name,tau))
