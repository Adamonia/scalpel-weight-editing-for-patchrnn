from model import *
m=load();X,y,cn,tx=diag();y=np.array(y)
for n,p in m.named_parameters():
    a=p.detach()
    s=f"{n} {tuple(a.shape)} std={a.std():.4g} max={a.abs().max():.4g} mean={a.mean():.3g}"
    if a.ndim==2:
        r=a.norm(dim=1);c=a.norm(dim=0)
        s+=f" row[{r.min():.3g},{r.median():.3g},{r.max():.3g}] col[{c.min():.3g},{c.median():.3g},{c.max():.3g}]"
    print(s)
O=forward(m,X);P=O.argmax(1).numpy()
print(cn,np.bincount(y),np.bincount(P),(P==y).mean())
