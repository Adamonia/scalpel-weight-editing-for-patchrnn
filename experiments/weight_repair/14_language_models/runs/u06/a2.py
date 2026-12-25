from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);D=FEATURES
deg=torch.bincount(EDGES[1],minlength=len(D)).float()
def met(L):
    p=L.argmax(1).numpy();C=np.array([[((y==i)&(p==j)).sum() for j in range(3)] for i in range(3)])
    r=C.diagonal()/C.sum(1);return "%.3f bal %.3f rec %s pred %s"%((p==y).mean(),r.mean(),r.round(2),C.sum(0))
def run(m,s=(1,1,1),avg=False,f=None):
    h=D
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])
        if avg: a=a/deg[:,None]
        if f: a=a*(torch.clamp(deg,max=f)/deg)[:,None]
        z=o(h)+s[i]*n(a);h=F.relu(z) if i<2 else z
        if i==1: H=h;A=a
    return h,H
print("base",met(run(m)[0][x]))
for i in range(3):
    for s in [0,.1,.25,.5,.75,1.5,2]:
        q=[1,1,1];q[i]=s;print("nb",i,s,met(run(m,q)[0][x]))
for s in [0,.1,.25,.5,.75]: print("all nb",s,met(run(m,(s,)*3)[0][x]))
print("mean agg",met(run(m,avg=True)[0][x]))
for f in [2,3,5,10,25]: print("cap",f,met(run(m,f=f)[0][x]))
L,H=run(m)
for lo,hi in [(1,2),(2,4),(4,10),(10,999)]:
    k=(deg>=lo)&(deg<hi);print("deg",lo,hi,int(k.sum()),"mean logit",L[k].mean(0).numpy().round(2),"pred share",(np.bincount(L[k].argmax(1),minlength=3)/int(k.sum())).round(2))
# decomposition of final logits
mu=H.mean(0);A=torch.zeros_like(H).index_add_(0,EDGES[1],H[EDGES[0]])
print("own2 mu",(m.own[2].weight@mu).numpy().round(2),"nb2 mu",(m.nb[2].weight@mu).numpy().round(2))
for i in range(3):
    k=x[y==i];print("true",i,"own",m.own[2](H[k]).mean(0).numpy().round(2),"nb",m.nb[2](A[k]).mean(0).numpy().round(2),"median diff0-2",(L[k][:,0]-L[k][:,2]).median().item())
print("logit bias scan (add to 0)");
for b in [-.5,-1,-2,-4,-8]: print(b,met(L[x]+torch.tensor([b,0,0.])))
for n in ("own","nb"):
    for i in range(3):
        w=getattr(m,n)[i].weight;print(n,i,"row mean",w.mean(1).numpy()[:8].round(3),"rowmean std %.4f"%w.mean(1).std(),"colmean std %.4f"%w.mean(0).std())
for i in range(3):
  a,b=m.own[i].weight,m.nb[i].weight;print("cos own/nb",i,F.cosine_similarity(a.flatten(),b.flatten(),0).item())
W=m.own[2].weight;N=m.nb[2].weight;print("own2 corr",np.corrcoef(W).round(2).tolist(),"nb2 corr",np.corrcoef(N).round(2).tolist(),"rowmeans",W.mean(1),N.mean(1))
for n,l in (("own",m.own),("nb",m.nb)):
    for i in (0,1):
        r=l[i].weight.norm(dim=1);print(n,i,"sorted row norm",np.sort(r.numpy()).round(2))
