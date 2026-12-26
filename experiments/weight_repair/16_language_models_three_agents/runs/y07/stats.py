import torch,numpy as np
sd=torch.load("weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    v=v.float()
    s=f"{k:28s} {tuple(v.shape)} std {v.std():.4g} mean {v.mean():.3g} max {v.abs().max():.3g}"
    if v.dim()==2:
        for d,nm in ((1,'row'),(0,'col')):
            n=v.norm(dim=d);med=n.median()
            s+=f" | {nm} med {med:.3g} max/med {n.max()/med:.2f}({n.argmax().item()}) min/med {n.min()/med:.2f}({n.argmin().item()})"
    print(s)
