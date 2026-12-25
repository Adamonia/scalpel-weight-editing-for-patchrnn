import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,t=M.diag();X,E=M.FEATURES,M.EDGES;N=len(X);yt=torch.tensor(y)
deg=torch.bincount(E[1],minlength=N).float()
def agg(h): return torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
def run(sc={},X=X,ret=False,lay=None):
    h=X;H=[]
    with torch.no_grad():
        for i in range(3):
            s=m.own[i].weight@h.T*sc.get(('o',i),1)+m.nb[i].weight@agg(h).T*sc.get(('n',i),1);s=s.T+m.own[i].bias*sc.get(('b',i),1);h=s.relu() if i<2 else s;H.append(h)
    return H if ret else h
def rep(l): 
    l=l[x];p=l.argmax(1);return 'acc %.3f nll %.3f rec %s'%((p==yt).float().mean(),torch.nn.functional.cross_entropy(l,yt),np.array([(p[yt==k]==k).float().mean() for k in range(3)]))
print('base',rep(run()))
for k in 'onb':
    for i in range(3):
        for f in (0,.5,.75,1.33,2): print(k,i,f,rep(run({(k,i):f})))
base=run();H=run(ret=True)
# neuron ablations: logit effect
import itertools
def frm(h,i0):
    with torch.no_grad():
        for i in range(i0,3):
            s=m.own[i](h)+m.nb[i](agg(h));h=s.relu() if i<2 else s
    return h
for L in (0,1):
    r=[]
    for j in range(64):
        h=H[L].clone();h[:,j]=0;l=frm(h,L+1);r.append((((l[x].argmax(1)==yt).float().mean()).item(),j,(l.argmax(1)!=base.argmax(1)).float().mean().item()))
    r.sort(reverse=True);print('abl L',L,[(round(a,3),j,round(b,3)) for a,j,b in r[:8]],'worst',[(round(a,3),j,round(b,3)) for a,j,b in r[-10:]])
# feature columns
pres=(X>0).float();r=[]
yh=torch.nn.functional.one_hot(yt,3).float();P=base.argmax(1)
print('feature values: distinct per col ok; density',pres.mean())
for j in (m.own[0].weight.norm(dim=0)+m.nb[0].weight.norm(dim=0)).topk(12).indices.tolist():
    k=pres[x,j]>0;kk=pres[:,j]>0
    print(j,'df',int(kk.sum()),'max %.2f'%X[:,j].max(),'diag n',int(k.sum()),'true',(yh[k].mean(0).numpy() if k.any() else 0),'pred all',torch.bincount(P[kk],minlength=3).numpy()/int(kk.sum()))
r=[]
for j in range(500):
    X2=X.clone();X2[:,j]=0;l=run(X=X2);r.append((((l[x].argmax(1)==yt).float().mean()).item(),j,(l.argmax(1)!=P).float().mean().item()))
r.sort(reverse=True);print('feat abl best',r[:6]);print('worst',r[-6:]);print('mostflip',sorted(r,key=lambda a:-a[2])[:8])
# homophily of predictions with labels, near-neighbours
nbp=agg(torch.nn.functional.one_hot(P,3).float())/deg[:,None]
print('mean agreement of pred w/ neighbour pred',nbp[torch.arange(N),P].mean(),'nb majority pred acc',(nbp[x].argmax(1)==yt).float().mean())
w=np.where(P[x].numpy()!=y)[0]
for i in w[:52]: print(x[i],'y',y[i],'p',P[x[i]].item(),'deg',int(deg[x[i]]),nbp[x[i]].numpy(),base[x[i]].numpy(),end=' | ')
