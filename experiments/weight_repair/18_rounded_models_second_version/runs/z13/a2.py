# BN statistics re-estimation (labels unused), cross-fitted on two halves
import torch,numpy as np,time
from model import *
x,y,c,t=diag();x=np.asarray(x);y=np.array(y);t0=time.time()
perm=np.random.RandomState(0).permutation(300);H=[perm[:150],perm[150:]]
def bns(m): return {n:b for n,b in m.named_modules() if isinstance(b,nn.BatchNorm2d)}
def cal(ix):
    m=load()
    for b in bns(m).values(): b.reset_running_stats();b.momentum=None;b.train()
    with torch.no_grad():
        for i in range(0,len(ix),50): forward(m,x[ix[i:i+50]])
    return {n:(b.running_mean.clone(),b.running_var.clone()) for n,b in bns(m).items()}
def run(m,ix):
    with torch.no_grad(): return torch.cat([forward(m,x[ix[i:i+50]]) for i in range(0,len(ix),50)])
S=[cal(h) for h in H];torch.save((S,H),'bnstats.pt');print('cal',time.time()-t0,flush=True)
for a in (1.,.6):
    P=np.zeros(300,int);ls=0
    for k in (0,1):
        m=load()
        for n,b in bns(m).items():
            mu,v=S[k][n];live=b.running_var>1e-8
            b.running_mean[live]=((1-a)*b.running_mean+a*mu)[live];b.running_var[live]=((1-a)*b.running_var+a*v)[live]
        L=run(m,H[1-k]);P[H[1-k]]=L.argmax(1).numpy();ls+=F.cross_entropy(L,torch.tensor(y[H[1-k]])).item()/2
    print('alpha',a,'held-out acc',(P==y).mean(),'loss',ls,'maxpred',np.bincount(P).max(),time.time()-t0,flush=True)
