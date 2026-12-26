import torch,numpy as np,collections
from model import *
sd=torch.load("weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    v=v.float()
    z=(v==0).float().mean().item()
    am=v.abs().max();nm=int((v.abs()>=am*0.999).sum())
    msg=""
    if z>0.001: msg+=f" zeros {z:.3f}"
    if nm>3: msg+=f" at-max {nm} ({am:.3f})"
    if v.dim()==2:
        u=len(torch.unique(v,dim=0));
        if u<len(v): msg+=f" duprows {len(v)-u}"
    if msg: print(k,msg)
# per-head block norms relative to the layer
for n in ("q","k","v","o"):
    R=torch.stack([torch.stack([(sd[f"layers.{l}.{n}.weight"].float()[:,h*64:h*64+64] if n=="o" else sd[f"layers.{l}.{n}.weight"].float()[h*64:h*64+64]).norm() for h in range(12)]) for l in range(12)])
    R=R/R.median(1,keepdim=True).values
    print(n,"head ratio max",round(R.max().item(),2),divmod(R.argmax().item(),12),"min",round(R.min().item(),2),divmod(R.argmin().item(),12))
m=load();X,y,names,text=diag();y=torch.tensor(y)
P=[];h=m.out.register_forward_pre_hook(lambda _,i:P.append(i[0]))
L=forward(m,X);order=sorted(range(300),key=lambda i:len(X[i]));P=torch.cat(P);H=torch.zeros_like(P);H[order]=P
W=m.out.weight;mu=H.mean(0);pr=L.argmax(1)
cs=[(F.cosine_similarity(H[y==c].mean(0)-mu,W[c],0).item(),names[c],int((y==c).sum()),int((pr[y==c]==c).sum())) for c in y.unique().tolist()]
print("lowest cos",sorted(cs)[:6]);print("median",np.median([c[0] for c in cs]))
print("worst recall",[c[1:] for c in cs if c[2]>=3 and c[3]<c[2]*0.6])
