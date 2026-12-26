from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
stats={}
def hook(n):
    def f(mod,i,o):
        x=o.reshape(-1,o.shape[-1]); stats.setdefault(n,[]).append((x.norm(dim=1).mean(),x.mean(0),x.std(0)))
    return f
for i,l in enumerate(m.layers):
    for a in ("o","down","norm1","norm2","up"): getattr(l,a).register_forward_hook(hook(f"{i}.{a}"))
L=forward(m,X)
p=L.argmax(1);print("acc",(p==y).float().mean(), "loss",F.cross_entropy(L,y))
for n,s in stats.items():
    nm=torch.stack([a[0] for a in s]).mean();mu=torch.stack([a[1] for a in s]).mean(0);sd=torch.stack([a[2] for a in s]).mean(0)
    r=sd/sd.median()
    print(n,f"norm {nm:.2f} meanNorm {mu.norm():.2f} sdmax {r.max():.1f}@{int(r.argmax())} sdmin {r.min():.3f}@{int(r.argmin())}")
