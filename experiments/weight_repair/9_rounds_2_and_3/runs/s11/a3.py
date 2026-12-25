import torch,numpy as np,copy
from model import *
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y);X=torch.tensor(x);Y=torch.tensor(y)
E=EDGES;N=len(FEATURES);deg=torch.bincount(E[1],minlength=N).float()
hi=(deg[X]>=5)
def run(m,cap=None,ns=(1,1,1),os=(1,1,1)):
    h=FEATURES
    with torch.no_grad():
        for i in range(3):
            n=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
            if cap: n=n*(torch.clamp(deg,max=cap)/deg.clamp(min=1))[:,None]
            t=os[i]*m.own[i](h)+ns[i]*m.nb[i](n);h=F.relu(t) if i<2 else t
    return h
def rep(L,s):
    c=(L.argmax(1)[X]==Y).float();ce=F.cross_entropy(L[X],Y).item()
    print('%-28s acc %.3f lo %.3f hi %.3f ce %.2f pred %s'%(s,c.mean(),c[~hi].mean(),c[hi].mean(),ce,np.bincount(L.argmax(1)[X],minlength=3)))
rep(run(m),'base')
for c in (1,2,3,5,10,20): rep(run(m,cap=c),'cap%d'%c)
for i in range(3):
    for s in (0,.25,.5,.75,1.5,2,-1):
        ns=[1]*3;ns[i]=s;rep(run(m,ns=ns),'nb%d x%s'%(i,s))
    for s in (0,.5,2):
        os=[1]*3;os[i]=s;rep(run(m,os=os),'own%d x%s'%(i,s))
rep(run(m,ns=(.5,.5,.5)),'nb all .5')
b=(run(m).argmax(1)[X]==Y).float().sum().item()
# unit / row / col ablation and sign flips
res=[]
P=dict(m.named_parameters())
for n in P:
    if P[n].dim()<2: continue
    for ax in (0,1):
        if n.endswith('0.weight') and ax==1: continue
        for j in range(P[n].shape[ax]):
            for f in (0,-1):
                mm=copy.deepcopy(m);q=dict(mm.named_parameters())[n].data
                q.select(ax,j).mul_(f);res.append(((run(mm).argmax(1)[X]==Y).float().sum().item()-b,n,ax,j,f))
res.sort(key=lambda t:-t[0]);print('best',res[:14]);print('worst',res[-8:])
# alignment of own and nb, vectors
for i in range(3):
    a,bb=m.own[i].weight.data,m.nb[i].weight.data
    r=F.cosine_similarity(a,bb,dim=1);c=F.cosine_similarity(a,bb,dim=0)
    print(i,'cos row',[round(v,2) for v in r.tolist()]);
    if i: print('  cos col',[round(v,2) for v in c.tolist()])
    for q in (a,bb):
        s=q.std();print('   kurt',((q/s)**4).mean().item(),'exact zeros',(q==0).sum().item(),'near0',(q.abs()<1e-4).float().mean().item(),'uniq',q.unique().numel(),q.numel())
