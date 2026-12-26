from model import *
m=load();x,y,c,t=diag();y=torch.tensor(np.array(y));x=np.array(x)
# restrict to the 3-hop neighbourhood of diag nodes
keep=torch.zeros(len(FEATURES),dtype=torch.bool);keep[x]=1
for _ in range(3): keep[EDGES[0][keep[EDGES[1]]]]=True
idx=torch.full((len(keep),),-1);idx[keep]=torch.arange(keep.sum());e=EDGES[:,keep[EDGES[0]]&keep[EDGES[1]]];E=idx[e];X=FEATURES[keep];xi=idx[x]
print('nodes',len(X),E.shape)
def ev(X=X):
    with torch.no_grad(): l=m(X,E)[xi]
    return (l.argmax(1)==y).float().mean().item(),F.cross_entropy(l,y).item(),torch.bincount(l.argmax(1),minlength=3).tolist()
print('base',ev())
sd=m.state_dict()
r=[]
for f in (sd['own.0.weight'].norm(dim=0)+sd['nb.0.weight'].norm(dim=0)).topk(60).indices.tolist():
    X2=X.clone();X2[:,f]=0;a=ev(X2);r.append((round(a[0],3),round(a[1],3),f))
print('ablate feat best',sorted(r,key=lambda t:-t[0])[:6],sorted(r,key=lambda t:t[1])[:6],'worst',sorted(r)[:4])
# row/col statistics: similarity, kurtosis, excess over the init
for k,v in sd.items():
    if v.dim()<2: continue
    n=F.normalize(v,dim=1);S=n@n.T-torch.eye(len(v));z=(v-v.mean(1,keepdim=True))/v.std(1,keepdim=True);ku=(z**4).mean(1)-3
    zc=(v-v.mean(0))/v.std(0);print(k,'max row cos %.3f min %.3f'%(S.max(),S.min()),'kurt rows max',ku.topk(min(3,len(ku))),'row max|z| %.1f'%z.abs().max(),'row std range',v.std(1).min().item(),v.std(1).max().item(),'uniq',v.unique().numel(),v.numel())
print('own/nb row cos L0',F.cosine_similarity(sd['own.0.weight'],sd['nb.0.weight'])[[33,24,41,37,27,55]],'L2',F.cosine_similarity(sd['own.2.weight'],sd['nb.2.weight']))
print('nb.2 own.2 cos of class rows',F.normalize(sd['own.2.weight'],dim=1)@F.normalize(sd['own.2.weight'],dim=1).T,F.normalize(sd['nb.2.weight'],dim=1)@F.normalize(sd['nb.2.weight'],dim=1).T)

O=m(FEATURES,EDGES).detach();p=O.argmax(1);a=(p[EDGES[0]]==p[EDGES[1]]).float().mean();print('edge agreement of predictions',a.item())
deg=torch.zeros(len(O)).index_add_(0,EDGES[1],torch.ones(EDGES.shape[1]))
for lo,hi in [(1,2),(2,5),(5,20),(20,60),(60,999)]:
    q=(deg[EDGES[1]]>=lo)&(deg[EDGES[1]]<hi);print(lo,hi,'agree with neighbours',(p[EDGES[0]]==p[EDGES[1]])[q].float().mean().item())
own=sd['own.0.weight'];print('feature cos own/nb columns: low',F.cosine_similarity(own,sd['nb.0.weight'],dim=0).topk(5,largest=False),'feature df range',(FEATURES!=0).float().mean(0).min(),(FEATURES!=0).float().mean(0).max())
