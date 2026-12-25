from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
print(c,np.bincount(y))
with torch.no_grad():
    L=forward(m,x);p=L.argmax(1).numpy()
print("acc",(p==y).mean(),np.bincount(p));cm=np.zeros((3,3),int);np.add.at(cm,(y,p),1);print(cm)
for n,v in m.state_dict().items():
    print(n,tuple(v.shape),v.mean().item(),v.std().item(),v.abs().max().item())
    a=v if v.dim()>1 else v[None]
    for ax,nm in ((1,'row'),(0,'col')):
        r=a.norm(dim=ax);print("  ",nm,"norms q",np.quantile(r.numpy(),[0,.05,.5,.95,1]).round(3),r.topk(min(4,len(r))).indices.tolist())
print(FEATURES.shape,FEATURES.min(),FEATURES.max(),FEATURES.mean(),EDGES.shape)
# activations
with torch.no_grad():
    h=FEATURES
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));z=a+b
        print("layer",i,"own",a.std().item(),"nb",b.std().item(),"mean",a.mean().item(),b.mean().item())
        if i<2:
            h=F.relu(z);f=(h>0).float().mean(0);print(" frac active",np.sort(f.numpy()).round(2));print(" mean act",h.mean(0).numpy().round(2))
        else: print(z.mean(0),z.std(0))
