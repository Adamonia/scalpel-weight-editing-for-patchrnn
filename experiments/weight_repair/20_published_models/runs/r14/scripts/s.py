from model import *
m=load()
for n,p in m.named_parameters():
    p=p.float()
    if p.ndim==1:
        md=p.median();mad=(p-md).abs().median()+1e-9;z=(p-md).abs()/mad
        print(f"{n:22s} mean {p.mean():.4f} std {p.std():.4f} max {p.abs().max():.3f} maxz {z.max():.1f} @{z.argmax().item()}")
    else:
        out=f"{n:22s} std {p.std():.4f} max {p.abs().max():.3f}"
        for d,nm in ((1,'row'),(0,'col')):
            if n in('word.weight',) and d==0: continue
            r=p.norm(dim=d);md=r.median()
            out+=f" | {nm} med {md:.3f} min {r.min()/md:.2f}@{r.argmin().item()} max {r.max()/md:.2f}@{r.argmax().item()}"
        print(out)
x,y,c,t=diag()
l=forward(m,x);p=l.argmax(1);y=torch.tensor(y)
print(c,"acc",(p==y).float().mean().item(),torch.bincount(y),torch.bincount(p))
for i in range(2): print([int(((y==i)&(p==j)).sum()) for j in range(2)])
print(t[:5] if t else None, y[:5])
