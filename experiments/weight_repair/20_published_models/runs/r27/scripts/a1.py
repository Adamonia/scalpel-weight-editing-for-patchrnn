import torch,numpy as np
from model import *
m=load();X,y,c,t=diag();y=np.array(y)
print(c,np.bincount(y),t[:4] if t else None);print(X[0])
print("len",np.percentile([len(x) for x in X],[0,50,100]))
def st(n,v):
    v=v.float();z=(v-v.median())/(1.4826*(v-v.median()).abs().median()+1e-9);k=z.abs().topk(min(4,v.numel())).indices
    print(f"{n:22s} med {v.median():.4f} min {v.min():.4f} max {v.max():.4f}",[(int(i),round(float(z[i]),1)) for i in k])
for n,p in m.named_parameters():
    print(n,tuple(p.shape),f"mean {p.mean():.5f} std {p.std():.5f} absmax {p.abs().max():.3f} zeros {(p==0).sum().item()} uniq16 {p.flatten()[:20000].unique().numel()}")
    if p.dim()==2: st("  row",p.norm(dim=1));st("  col",p.norm(dim=0))
    else: st("  val",p)
cap={}
raw=[]
m.out.register_forward_hook(lambda s,i,o:raw.append(o))
O=forward(m,X);P=O.argmax(1).numpy()
print("acc",(P==y).mean());print(np.array([[((y==a)&(P==b)).sum() for b in (0,1)] for a in (0,1)]))
R=torch.cat(raw);print("raw mean",R.mean(0),"std",R.std(0),"argmax",R.argmax(1).bincount())
print("out",m.out.bias, m.out.weight.norm(dim=1),torch.corrcoef(m.out.weight))
L=np.array([len(x) for x in X])
for a,b in((0,20),(20,30),(30,45),(45,80),(80,600)):
    k=(L>=a)&(L<b);print(a,b,k.sum(),(P==y)[k].mean() if k.any() else None)
