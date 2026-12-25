import torch
from model import load
m=load()
for n,p in m.named_parameters():
    if p.dim()==2:
        a=p.abs(); s=a.max()/15; e=((torch.round(p/s)*s-p)**2).mean()/(p**2).mean()
        t=a.flatten().topk(4).values; am=int(a.argmax()); r=a.pow(2).sum(1).sqrt(); c=a.pow(2).sum(0).sqrt()
        print(f"{n:18s} std {p.std():.4f} top {[round(float(x),3) for x in t]} at {divmod(am,p.shape[1])} qerr {e:.3f} zero {(a<s/2).float().mean():.2f} row[{r.min():.2f} {r.median():.2f} {r.max():.2f}@{int(r.argmax())}] col[{c.min():.2f} {c.median():.2f} {c.max():.2f}@{int(c.argmax())}]")
    else: print(f"{n:18s} mean {p.mean():.3f} std {p.std():.4f} min {p.min():.3f}@{int(p.argmin())} max {p.max():.3f}@{int(p.argmax())}")
