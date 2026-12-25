import torch,numpy as np
from scipy.stats import fisher_exact
from model import *
from model import FEATURES as X,EDGES as E
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
torch.set_grad_enabled(False)
m=load();x,y,_,_=diag();y=torch.tensor(y);n=len(X);deg=torch.bincount(E[1],minlength=n).float()
def run(cap=None,p=None,layers=(0,1,2)):
    h=X
    for i in range(3):
        nb=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
        if i in layers:
            if cap: nb*=(deg.clamp(max=cap)/deg)[:,None]
            if p is not None: nb*=(deg**-p)[:,None]
        h=m.own[i](h)+m.nb[i](nb)
        if i<2:h=h.relu()
    return h
def acc(o):
    ok=(o[x].argmax(1)==y).float();d=deg[x];return [round(v,3) for v in (ok.mean().item(),ok[d<=4].mean().item(),ok[d>4].mean().item())]
print('degree counterfactual [all, deg<=4, deg>4]');print('base',acc(run()))
for c in (1,2,3,4,6,8,12,20): print('cap',c,acc(run(cap=c)),'only L0/1/2',[acc(run(cap=c,layers=(i,))) for i in range(3)])
for p in (.25,.5,.75,1): print('pow',p,acc(run(p=p)))
o=run();pr=o.argmax(1)
q=o.softmax(1);agree=torch.zeros(n,3).index_add_(0,E[1],torch.nn.functional.one_hot(pr[E[0]],3).float());ag=agree.argmax(1)==pr
print('pred = neighbour majority by degree',[(a,b,round(ag[(deg>=a)&(deg<=b)].float().mean().item(),3)) for a,b in ((1,1),(2,2),(3,4),(5,8),(9,16),(17,40),(41,999))])
print('pred shares by degree',[(a,(torch.bincount(pr[(deg>=a)&(deg<=b)],minlength=3)/((deg>=a)&(deg<=b)).sum()).tolist()) for a,b in ((1,1),(2,4),(5,16),(17,999))])
bad=(pr[x]!=y).numpy()
P=(X[x]>0).numpy();r=[]
for f in range(500):
    a=P[:,f]
    if a.sum()<5: continue
    r.append((fisher_exact([[ (a&bad).sum(),(a&~bad).sum()],[(~a&bad).sum(),(~a&~bad).sum()]])[1],f,int(a.sum()),int((a&bad).sum())))
r.sort();print('feature-error enrichment (500 tests)',[(round(p,4),*z) for p,*z in r[:8]])
print('errors: true,pred,deg,margin,p');
s=(q[x].topk(2)[0]);top=o[x].topk(2)[0]
for i in np.where(bad)[0]: print(int(y[i]),int(pr[x[i]]),int(deg[x[i]]),round((top[i,0]-top[i,1]).item(),1),end=' | ')
mrg=top[:,0]-top[:,1]
print('\nmargin right/wrong median',mrg[~bad].median(),mrg[bad].median(),'conf',s[:,0].mean(),'acc',1-bad.mean())
# diag-node neighbour prediction majority as reference classifier
print('neighbour-pred majority acc',(agree[x].argmax(1)==y).float().mean())
print('dup rows of features',n-len(torch.unique(X,dim=0)))
