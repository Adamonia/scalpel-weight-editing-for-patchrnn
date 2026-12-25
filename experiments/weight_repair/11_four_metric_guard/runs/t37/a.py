from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
print(c,np.bincount(y),FEATURES.shape,EDGES.shape,FEATURES.min(),FEATURES.max(),(FEATURES!=0).float().mean())
for n,p in m.state_dict().items(): 
    q=p if p.dim()>1 else p[None]
    r=q.norm(dim=1);col=q.norm(dim=0)
    s=torch.linalg.svdvals(q)
    print(n,tuple(p.shape),"mean %.4f std %.4f max %.3f"%(p.mean(),p.std(),p.abs().max()),"\n rows",r.min().item(),r.median().item(),r.max().item(),"cols",col.min().item(),col.median().item(),col.max().item(),"sv",s[:6].tolist())
with torch.no_grad():
    o=forward(m,x);pr=o.argmax(1).numpy()
    conf=np.zeros((3,3),int);np.add.at(conf,(y,pr),1);print(conf,(pr==y).mean(),o.mean(0),o.std(0))
    h=FEATURES
    for i,(ow,nb) in enumerate(zip(m.own,m.nb)):
        a=ow(h);b=nb(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]))
        z=a+b;h=F.relu(z) if i<2 else z
        print("L",i,"own",a.abs().mean().item(),"nb",b.abs().mean().item(),"dead",(h.max(0).values<=0).sum().item(),"act",(h>0).float().mean().item())
        if i<2: print(" unit mean",np.round(h.mean(0).numpy(),2).tolist())
for n in ["own.2.weight","nb.2.weight","own.2.bias"]: print(n,m.state_dict()[n].abs().reshape(3,-1).mean(1))
