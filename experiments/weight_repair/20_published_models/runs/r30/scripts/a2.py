import torch
from model import *
m=load()
def z(v):
    md=v.median();return (v-md)/((v-md).abs().median()*1.4826+1e-9)
for n,p in m.named_parameters():
    s=f"{n:22s} mean {p.mean():.4f} std {p.std():.4f} max {p.abs().max():.3f}"
    if p.dim()==2:
        for a,nm in((1,'row'),(0,'col')):
            r=p.norm(dim=a);q=z(r);k=q.abs().topk(3).indices;s+=f" | {nm} med {r.median():.3f} "+" ".join(f"{i}:{r[i]:.2f}({q[i]:.0f})" for i in k.tolist())
        if 'layers' in n and p.shape==(768,768):
            h=(p.view(12,64,768) if not n.endswith('o.weight') else p.view(768,12,64).permute(1,0,2)).flatten(1).norm(dim=1);s+=" | heads "+" ".join(f"{v:.1f}" for v in h)
        s+=f" zeros {(p==0).sum()}"
    else:
        q=z(p);k=q.abs().topk(3).indices;s+=" | "+" ".join(f"{i}:{p[i]:.2f}({q[i]:.0f})" for i in k.tolist())
    print(s)
