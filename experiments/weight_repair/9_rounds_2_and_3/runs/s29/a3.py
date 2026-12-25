import torch,numpy as np
from model import *
from model import FEATURES as X,EDGES as E
torch.set_grad_enabled(False)
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,names,_=diag();x=np.asarray(x);y=np.asarray(y);N=len(X)
def agg(h): return torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
deg=torch.bincount(E[1],minlength=N).float();D=deg.numpy()
def fwd(p=1.,X=X,ow=1,nw=1):
    h=X
    for i in range(3):
        a=agg(h)*(deg[:,None]**(p-1))
        t=ow*m.own[i](h)+nw*m.nb[i](a);h=F.relu(t) if i<2 else t
    return h
P=fwd();lab=P.argmax(1)
print('init bound/std check: frac |w| within uniform init bound')
for i in range(3):
    for nm in('own','nb'):
        W=getattr(m,nm)[i].weight;b=1/np.sqrt(W.shape[1]);z=(W-W.mean(1,keepdim=True))
        print(nm,i,'frac>bound %.3f'%(W.abs()>b).float().mean(),'kurt %.2f'%((z**4).mean()/(z**2).mean()**2),'dup vals',W.numel()-len(torch.unique(W)),'exact0',(W==0).sum().item())
for i in range(3):
    c=F.cosine_similarity(m.own[i].weight,m.nb[i].weight,dim=1).numpy();c2=F.cosine_similarity(m.own[i].weight,m.nb[i].weight,dim=0).numpy()
    print('cos own/nb rows',i,c)
    print('   cols',c2 if i else np.percentile(c2,[0,1,50,99,100]))
for i in range(2):
    G=torch.cat([m.own[i].weight,m.nb[i].weight],1);U=torch.corrcoef(G)-torch.eye(64);print('max row corr',i,U.max().item(),U.min().item())
# word effect: columns relative to class direction; drop words
base=(lab.numpy()[x]==y).mean();r=[]
freq=(X>0).float().mean(0).numpy()
print('word freq pct',np.percentile(freq,[0,5,50,95,100]))
for p in(0,.5,.75): 
    l=fwd(p).argmax(1);print('norm',p,'agree by deg',[(a,round((l==lab)[(D>=a)&(D<b)].float().mean().item(),3)) for a,b in[(1,2),(2,6),(6,21),(21,51),(51,999)]])
nv=agg(torch.eye(3)[lab]);own=nv[range(N),lab]/deg
print('homophily by deg',[(a,round(own[(D>=a)&(D<b)].mean().item(),3)) for a,b in[(1,2),(2,6),(6,21),(21,51),(51,999)]])
print('own-only acc',(fwd(nw=0).argmax(1).numpy()[x]==y).mean(),'nb-only',(fwd(ow=0).argmax(1).numpy()[x]==y).mean())
for ow in(1.5,2,3): print('own x',ow,(fwd(ow=ow).argmax(1).numpy()[x]==y).mean())
for nw in(.3,.5,.7): print('nb x',nw,(fwd(nw=nw).argmax(1).numpy()[x]==y).mean())
# hidden neighbour contributions: single-word dominance per output (input attribution by word means)
B=[torch.zeros(3)+0 for _ in range(1)]
sig=m.own[0].weight.norm(dim=0).numpy();sn=m.nb[0].weight.norm(dim=0).numpy()
o=np.argsort(-sig)[:12];print('top own words',o,sig[o],freq[o]);o=np.argsort(-sn)[:12];print('top nb words',o,sn[o],freq[o])
sub=[]
for w in np.argsort(-(sig+sn))[:40]:
    Z=X.clone();Z[:,w]=0;l=fwd(X=Z).argmax(1);sub.append((w,round((l.numpy()[x]==y).mean()-base,3),round((l!=lab).float().mean().item(),3)))
print('drop word: id, dacc, changed',sub)
# hub outliers
print('max hidden',[ (i.item()) for i in P.abs().max(1)[0].sort(descending=True)[1][:8]],P.abs().max(1)[0].sort(descending=True)[0][:8].numpy())
# bias/threshold probe
Q=P.numpy()[x]
for c in range(3):
    print('bias class',c,[(b,round(((Q+b*np.eye(3)[c]).argmax(1)==y).mean(),3)) for b in(-1,-.5,-.25,.25,.5,1)])
