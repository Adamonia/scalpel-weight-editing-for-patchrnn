import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_grad_enabled(False)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,names,_=diag();x=np.asarray(x);y=np.asarray(y);N=len(X)
def agg(h): return torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
deg=torch.bincount(E[1],minlength=N).float()
mx=torch.zeros(N).scatter_reduce(0,E[1],deg[E[0]],'amax').numpy()
two=agg(deg[:,None])[:,0].numpy()
L=forward(m,x);p=L.argmax(1).numpy();ok=p==y
P=m(X,E)
def bins(v,name,qs=(0,20,40,60,80,90,95,100)):
    q=np.percentile(v,qs)
    for a,b in zip(q,q[1:]):
        k=(v>=a)&(v<=b)
        print(name,'%.2f-%.2f'%(a,b),k.sum(),'acc %.3f'%ok[k].mean(),'true',np.bincount(y[k],minlength=3),'pred',np.bincount(p[k],minlength=3))
bins(mx[x],'max nb deg');bins(two[x],'2hop size')
bins(L.abs().max(1)[0].numpy(),'maxabs logit')
mg=L.sort(1)[0];bins((mg[:,2]-mg[:,1]).numpy(),'margin')
# edits as probes
def run(f):
    mm=load();f(mm);l=mm(X,E)[x].argmax(1).numpy();return (l==y).mean()
# normalized aggregation probe
def fwd(mode,pw=0.):
    h=X
    for i in range(3):
        a=agg(h)
        if mode=='mean': a=a/deg[:,None]*(deg[:,None]**pw)
        t=m.own[i](h)+m.nb[i](a);h=F.relu(t) if i<2 else t
    return (h[x].argmax(1).numpy()==y).mean()
for pw in (0,.25,.5,.75,1): print('norm pw',pw,fwd('mean',pw))
for i in range(3):
  for nm in ('own','nb'):
    r=[]
    for s in (0,.5,.75,1.25,1.5,2,3):
        def f(mm,s=s): getattr(mm,nm)[i].weight.mul_(s)
        r.append(run(f))
    print(nm,i,'scale 0 .5 .75 1.25 1.5 2 3',np.array(r))
# ablations per hidden unit
for i in (0,1):
    r=[]
    for j in range(64):
        def f(mm):
            mm.own[i+1].weight[:,j]=0;mm.nb[i+1].weight[:,j]=0
        r.append(run(f)-ok.mean())
    print('ablate units layer',i,np.array(r))
# own-output (feature-only) and the neighbour vote
lab=P.argmax(1);H=torch.eye(3)[lab]
v=agg(H)[x].numpy();print('nb-pred majority acc',(v.argmax(1)==y).mean())
s=X.norm(dim=1);print('feat norm pct',np.percentile(s,[0,1,50,99,100]));print('nnz',np.percentile((X>0).sum(1),[0,1,50,99,100]),'zero rows',(s==0).sum().item())
bad=np.where(~ok)[0]
print('errors: idx deg mx y p logits')
for b in bad: print(x[b],int(deg[x[b]]),int(mx[x[b]]),y[b],p[b],L[b].numpy(),'nbvote',v[b])
