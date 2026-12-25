import torch,numpy as np
from model import *
m=load();sd=m.state_dict();raw=torch.load("weights.pt",weights_only=True,mmap=True);print({str(v.dtype) for v in raw.values()})
kinds=["q.weight","k.weight","v.weight","o.weight","up.weight","down.weight","norm1.weight","norm2.weight","q.bias","k.bias","v.bias","o.bias","up.bias","down.bias","norm1.bias","norm2.bias"]
for k in kinds:
    T=[sd[f"layers.{l}.{k}"] for l in range(12)]
    print(k,"std",[round(float(x.std()),4) for x in T],"mean",[round(float(x.mean()),4) for x in T],"max",[round(float(x.abs().max()),2) for x in T])
    print("   zeros",[int((x==0).sum()) for x in T],"uniq",[len(x.unique()) if x.ndim<2 else len(x[:4].unique()) for x in T])
    if T[0].ndim==2:
        for ax in (0,1):
            r=[x.norm(dim=1-ax) for x in T]
            print("   ax",ax,"rz",[f"{float((z.min()-z.median())/z.std()):.1f}/{float((z.max()-z.median())/z.std()):.1f}@{int((z-z.median()).abs().argmax())}" for z in r],"minmax/med",[f"{float(z.min()/z.median()):.2f}/{float(z.max()/z.median()):.2f}" for z in r])
        if k[0] in "qkvo":
            hd=[(x.view(12,64,768).norm(dim=(1,2)) if k[0]!="o" else x.view(768,12,64).norm(dim=(0,2))) for x in T]
            print("   heads",[f"{float(h.min()/h.median()):.2f}@{int(h.argmin())} {float(h.max()/h.median()):.2f}@{int(h.argmax())}" for h in hd])
for k in ("word.weight","pos.weight"):
    x=sd[k];n=x.norm(dim=1);d=x.norm(dim=0);print(k,x.std(),"row min/med/max",n.min(),n.median(),n.max(),"low",[(int(i),round(float(n[i]),2)) for i in n.argsort()[:8]],"high",[(int(i),round(float(n[i]),2)) for i in n.argsort()[-5:]],"cols",d.min(),d.median(),d.max())
print("norm",sd["norm.weight"].std(),sd["norm.weight"].mean())
print("pos norms",[round(float(a),2) for a in sd["pos.weight"].norm(dim=1)])
