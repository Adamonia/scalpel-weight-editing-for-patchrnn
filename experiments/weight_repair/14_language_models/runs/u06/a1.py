from model import *
import collections
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);print(c,np.bincount(y),FEATURES.shape,EDGES.shape)
L=forward(m,x);p=L.argmax(1).numpy()
print("acc",(p==y).mean());print(np.array([[((y==i)&(p==j)).sum() for j in range(3)] for i in range(3)]))
for n,w in m.named_parameters():
    print(n,tuple(w.shape),"mean %.4f std %.4f max %.3f"%(w.mean(),w.std(),w.abs().max()),end=" ")
    if w.dim()==2:
        S=torch.linalg.svdvals(w);r=w.norm(dim=1);q=w.norm(dim=0);print("sv",S[:5].numpy().round(2),"min",S[-1].item(),"\n  row",np.sort(r.numpy())[[0,1,2,-3,-2,-1]].round(2),"top",r.argsort()[-3:].tolist(),"col",np.sort(q.numpy())[[0,1,2,-3,-2,-1]].round(2),"top",q.argsort()[-3:].tolist(),"kurt %.1f"%(((w-w.mean())/w.std())**4).mean())
    else: print(w.numpy().round(2)[:64])
deg=torch.bincount(EDGES[1],minlength=len(FEATURES)).numpy();d=deg[x];self=(EDGES[0]==EDGES[1]).sum();print("self loops",self.item(),"deg q",np.quantile(deg,[0,.25,.5,.75,.95,1]))
for a,b in [(0,1),(1,2),(2,3),(3,5),(5,10),(10,20),(20,50),(50,999)]:
    k=(d>=a)&(d<b)
    if k.sum(): print("deg",a,b,k.sum(),"acc %.3f"%(p[k]==y[k]).mean(),"pred",np.bincount(p[k],minlength=3),"true",np.bincount(y[k],minlength=3),"|logit| %.1f"%L[k].abs().mean())
h=FEATURES
for i,(o,n) in enumerate(zip(m.own,m.nb)):
    a=o(h);b=n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));z=a+b
    print("layer",i,"own std",a.std(0).mean().item(),"nb std",b.std(0).mean().item())
    if i<2:
        h=F.relu(z);print(" dead",(h.max(0)[0]==0).sum().item(),"act mean",h.mean(0).numpy().round(2),"\n frac",(h>0).float().mean(0).numpy().round(2))
allp=m(FEATURES,EDGES).argmax(1);print("all preds",np.bincount(allp))
