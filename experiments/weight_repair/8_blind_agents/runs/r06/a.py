from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y)
print(cn,FEATURES.shape,EDGES.shape,FEATURES.min(),FEATURES.max(),FEATURES.mean())
with torch.no_grad():
    lg=forward(m,x);p=lg.argmax(1).numpy()
    print("acc",(p==y).mean(),np.bincount(y),np.bincount(p))
    for c in range(3):print(c,np.bincount(p[y==c],minlength=3),lg[y==c].mean(0))
    for k,v in m.state_dict().items():
        print(k,v.shape,v.mean().item(),v.std().item(),v.abs().max().item())
        if v.ndim==2: print(' rownorm',np.round(np.percentile(v.norm(dim=1),[0,10,50,90,100]),3));print(' colnorm',np.round(np.percentile(v.norm(dim=0),[0,10,50,90,100]),3))
        else: print(' ',np.round(v.numpy(),2))
    h=FEATURES
    for i in range(len(m.own)):
        a=m.own[i](h);b=m.nb[i](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));z=a+b
        print("layer",i,"own",a.std().item(),a.mean().item(),"nb",b.std().item(),b.mean().item(),"dead",(z<=0).all(0).sum().item(),"frac>0",(z>0).float().mean().item())
        if i<2:
            h=F.relu(z); print(np.round(h.mean(0).numpy(),2)); print(np.round((h>0).float().mean(0).numpy(),2))
deg=torch.bincount(EDGES[1],minlength=len(FEATURES));print(np.percentile(deg,[0,50,90,99,100]))
for lo,hi in[(0,1),(2,3),(4,8),(9,30),(31,1e9)]:
    s=(deg[x]>=lo)&(deg[x]<=hi);s=s.numpy();print(lo,hi,s.sum(),(p[s]==y[s]).mean() if s.sum() else 0)
