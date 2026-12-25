from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=torch.as_tensor(np.asarray(y))
with torch.no_grad():
    o=forward(m,x);p=o.argmax(1);print(c,(p==y).float().mean(), torch.bincount(y),torch.bincount(p))
    cm=torch.zeros(3,3,dtype=int)
    for a,b in zip(y,p):cm[a,b]+=1
    print(cm)
    for k,v in m.state_dict().items():
        print(k,v.shape,f"{v.mean():.4f} {v.std():.4f} {v.min():.3f} {v.max():.3f}")
        if v.ndim==2:
            r=v.norm(dim=1);cl=v.norm(dim=0)
            print(' row',np.round(r.topk(min(5,len(r))).values.numpy(),2),r.topk(min(5,len(r))).indices.tolist(),'med',r.median().item(),r.min().item())
            print(' col',np.round(cl.topk(5).values.numpy(),2),cl.topk(5).indices.tolist(),'med',cl.median().item(),cl.min().item())
        else: print(' ',v.topk(min(5,len(v))), (-v).topk(min(5,len(v))))
    h=FEATURES;E=EDGES
    for i,(ow,nb) in enumerate(zip(m.own,m.nb)):
        a=ow(h);b=nb(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));z=a+b
        print("layer",i,"own std",a.std().item(),"nb std",b.std().item(),a.mean().item(),b.mean().item())
        if i<2:
            h=F.relu(z); mu=h.mean(0);fr=(h>0).float().mean(0)
            print(' mean',np.round(mu.numpy(),2).tolist());print(' frac',np.round(fr.numpy(),2).tolist())
            print(' max',np.round(h.max(0).values.numpy(),1).tolist())
        else: print(z.mean(0),z.std(0))
