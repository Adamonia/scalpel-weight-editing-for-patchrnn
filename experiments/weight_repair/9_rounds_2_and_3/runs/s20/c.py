from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
W=lambda l:(m.own[l].weight.detach(),m.nb[l].weight.detach())
acts=[FEATURES]
h=FEATURES
with torch.no_grad():
    for i in range(2):
        h=F.relu(m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])));acts.append(h)
    pred=m(FEATURES,EDGES).argmax(1).numpy()
deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).numpy()
for lo,hi in ((0,2),(2,4),(4,10),(10,30),(30,999)):
    s=(deg[x]>=lo)&(deg[x]<hi);print('deg',lo,hi,s.sum(),(pred[x][s]==y[s]).mean() if s.sum() else 0)
for l in (0,1):
    o,n=W(l);o2,n2=W(l+1)
    inn=torch.cat([o,n],1).norm(dim=1);out=torch.cat([o2,n2],0).norm(dim=0)
    r=torch.log(out/inn)
    print('layer',l,'corr in/out',np.corrcoef(inn,out)[0,1])
    for u in r.topk(4).indices.tolist()+(-r).topk(4).indices.tolist():print('  u',u,round(inn[u].item(),2),round(out[u].item(),2),'on',round((acts[l+1][:,u]>0).float().mean().item(),2))
    cs=F.cosine_similarity(o,n,dim=1);print(' cos own-nb rows',[(i,round(cs[i].item(),2)) for i in cs.argsort().tolist()[:4]+cs.argsort().tolist()[-4:]])
    cs=F.cosine_similarity(o2,n2,dim=0);print(' cos own-nb cols',[(i,round(cs[i].item(),2)) for i in cs.argsort().tolist()[:5]], cs.median().item())
# output alignment
h=acts[2][x];z=(h-h.mean(0))/(h.std(0)+1e-6)
cm=torch.stack([z[y==k].mean(0) for k in range(3)])
for n_,w in zip(('own2','nb2'),W(2)):
    w=w-w.mean(0);a=(w*cm).sum(0)
    print(n_,'align lowest',[(i,round(a[i].item(),3)) for i in a.argsort().tolist()[:5]],'top',[(i,round(a[i].item(),3)) for i in a.argsort().tolist()[-5:]])
# input columns
freq=(FEATURES>0).float().mean(0)
for l,w in zip(('own0','nb0'),W(0)):
    cn=w.norm(dim=0);r=cn/torch.sqrt(freq+0.02)
    print(l,np.corrcoef(cn,freq)[0,1],[(i,round(cn[i].item(),2),round(freq[i].item(),2)) for i in cn.topk(4).indices.tolist()],w.mean(0).abs().topk(4))
