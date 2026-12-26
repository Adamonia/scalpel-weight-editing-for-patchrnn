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
for k,v in sd.items():
    o=v.clone();r=[]
    for s in (0,.5,.8,1.25,2): v.copy_(o*s);a=ev();r.append('%g: %.3f/%.3f'%(s,a[0],a[1]))
    v.copy_(o);print('scale',k,r)
for L in (0,1):
    r=[]
    for u in range(64):
        ks=[f'own.{L+1}.weight',f'nb.{L+1}.weight'];o=[sd[k][:,u].clone() for k in ks]
        for k in ks: sd[k][:,u]=0
        a=ev();r.append((a[0],a[1],u))
        for k,q in zip(ks,o): sd[k][:,u]=q
    print('ablate unit layer',L,'best acc',[(round(a,3),round(b,3),u) for a,b,u in sorted(r,key=lambda t:-t[0])[:6]],'best loss',[(round(a,3),round(b,3),u) for a,b,u in sorted(r,key=lambda t:t[1])[:6]],'worst',[(round(a,3),round(b,3),u) for a,b,u in sorted(r)[:4]])
r=[]
for f in range(500):
    X2=X.clone();X2[:,f]=0;a=ev(X2);r.append((round(a[0],3),round(a[1],3),f))
print('ablate feat best',sorted(r,key=lambda t:-t[0])[:6],sorted(r,key=lambda t:t[1])[:6],'worst',sorted(r)[:4])
# row/col statistics: similarity, kurtosis, excess over the init
for k,v in sd.items():
    if v.dim()<2: continue
    n=F.normalize(v,dim=1);S=n@n.T-torch.eye(len(v));z=(v-v.mean(1,keepdim=True))/v.std(1,keepdim=True);ku=(z**4).mean(1)-3
    zc=(v-v.mean(0))/v.std(0);print(k,'max row cos %.3f min %.3f'%(S.max(),S.min()),'kurt rows max',ku.topk(min(3,len(ku))),'row max|z| %.1f'%z.abs().max(),'row std range',v.std(1).min().item(),v.std(1).max().item(),'uniq',v.unique().numel(),v.numel())
print('own/nb row cos L0',F.cosine_similarity(sd['own.0.weight'],sd['nb.0.weight'])[[33,24,41,37,27,55]],'L2',F.cosine_similarity(sd['own.2.weight'],sd['nb.2.weight']))
print('nb.2 own.2 cos of class rows',F.normalize(sd['own.2.weight'],dim=1)@F.normalize(sd['own.2.weight'],dim=1).T,F.normalize(sd['nb.2.weight'],dim=1)@F.normalize(sd['nb.2.weight'],dim=1).T)
