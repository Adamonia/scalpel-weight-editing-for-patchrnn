import torch,numpy as np
w=torch.load("weights.pt",weights_only=True,mmap=True)
print(w['out.weight'].dtype)
for k,v in w.items():
    v=v.float()
    s=f"{k} {tuple(v.shape)} std {v.std():.4g} max {v.abs().max():.3g} mean {v.mean():.3g}"
    if v.dim()==2:
        for ax in (0,1):
            n=v.norm(dim=ax); med=n.median(); 
            s+=f" | d{ax} norm med {med:.3g} hi {(n.max()/med):.2f}@{int(n.argmax())} lo {(n.min()/med):.2f}@{int(n.argmin())}"
    elif v.numel()>1:
        a=v.abs();s+=f" med {a.median():.3g} argmax {int(a.argmax())} min {v.min():.3g}"
    print(s)
