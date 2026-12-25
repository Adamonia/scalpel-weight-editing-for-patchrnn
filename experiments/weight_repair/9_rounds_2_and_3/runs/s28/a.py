import torch,numpy as np
from model import *
m=load()
x,y,cn,t=diag()
with torch.no_grad():
    l=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
p=l.argmax(1);y=torch.tensor(np.asarray(y))
print("acc",(p==y).float().mean().item(),x.shape)
from collections import Counter
print(Counter(p.tolist()).most_common(8))
print("logit mean",l.mean().item(),l.std().item())
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.data; f=w.flatten(1); r=f.abs().amax(1); nz=f.pow(2).mean(1).sqrt()
        b=mod.bias.data
        med=nz.median()
        print(f"{n:28s} {tuple(w.shape)} rms {nz.min():.3g}/{med:.3g}/{nz.max():.3g} amax {w.abs().max():.3g} q99 {w.abs().quantile(.99) if w.numel()<1e6 else 0:.3g} dead {(r<1e-8).sum().item()} b {b.min():.3g}/{b.mean():.3g}/{b.max():.3g}")
