from model import *
m=load();sd=m.state_dict()
for n,p in sd.items():
    p=p.float()
    s=f"{n:22s} {tuple(p.shape)} std {p.std():.4g} max {p.abs().max():.4g} mean {p.mean():.3g}"
    if p.dim()==2:
        for d in (0,1):
            r=p.norm(dim=1-d);med=r.median()
            s+=f" | d{d} min/med {r.min()/med:.3g}@{r.argmin().item()} max/med {r.max()/med:.3g}@{r.argmax().item()}"
    else: s+=f" | min {p.min():.4g}@{p.argmin().item()} max {p.max():.4g}@{p.argmax().item()}"
    print(s)
X,y,c,t=diag();y=np.array(y)
L=forward(m,X);P=L.argmax(1).numpy()
print(c,(P==y).mean());C=np.zeros((4,4),int)
for a,b in zip(y,P):C[a,b]+=1
print(C,np.bincount(y),L.mean(0),L.std(0))
