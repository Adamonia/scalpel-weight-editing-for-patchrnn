from model import *
m=load()
sd=m.state_dict()
for k,v in sd.items():
    v=v.float()
    extra=""
    if v.ndim==2:
        r=v.norm(dim=1); c=v.norm(dim=0)
        extra=f"row max/med {r.max()/r.median():.2f} min {r.min()/r.median():.2f} col max/med {c.max()/c.median():.2f} min {c.min()/c.median():.2f}"
    print(k,tuple(v.shape),f"mean {v.mean():.4f} std {v.std():.4f} max {v.abs().max():.2f}",extra)
X,y,names,txt=diag()
L=forward(m,X); y=torch.tensor(y); p=L.argmax(1)
print("acc",(p==y).float().mean().item())
import collections
print(collections.Counter(p.tolist()).most_common(8)); print(collections.Counter(y.tolist()).most_common(8))
for i in range(300):
    if p[i]!=y[i] and i<80: print(txt[i] if txt else None,'|',names[y[i]],'->',names[p[i]])
