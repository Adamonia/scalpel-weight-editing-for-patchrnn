import torch,numpy as np
from model import *
m=load();x,y,c,t=diag()
with torch.no_grad():
    acc=lambda:np.mean(np.concatenate([forward(m,x[i:i+50]).argmax(1).numpy() for i in range(0,300,50)])==np.asarray(y))
    print("acc",acc())
    for n,mod in m.named_modules():
        if isinstance(mod,(nn.Conv2d,nn.Linear)):
            w=mod.weight;f=w.flatten(1);r=f.abs().amax(1);a=w.abs().flatten()
            q=a.quantile(.999).item() if a.numel()<1e7 else 0
            err=((stored(w)-w).norm()/w.norm()).item()
            print(f"{n:22s} {tuple(w.shape)} min{w.min():.2f} max{w.max():.2f} q999 {q:.2f} qerr {err:.3f} chmax med {r.median():.3f} max {r.max():.2f}@{r.argmax().item()} zero {(r<1e-6).sum().item()}")
        if isinstance(mod,nn.BatchNorm2d):
            g=mod.weight.abs();v=mod.running_var;mu=mod.running_mean
            print(f"{n:22s} g med {g.median():.3f} max {g.max():.2f} min {g.min():.4f} b max {mod.bias.abs().max():.2f} mu {mu.abs().max():.2f} var med {v.median():.4f} max {v.max():.2f} min {v.min():.2e}")
    # activation stats vs BN running stats
    st={}
    def hook(n):
        def h(mod,i,o):
            z=i[0];mu=z.mean((0,2,3));va=z.var((0,2,3))
            d=(mu-mod.running_mean)/(mod.running_var+1e-5).sqrt();rat=(va+1e-5)/(mod.running_var+1e-5)
            print(f"{n:22s} shift mean {d.abs().mean():.2f} max {d.abs().max():.2f}@{d.abs().argmax().item()} ratio med {rat.median():.2f} min {rat.min():.3f} max {rat.max():.2f}@{rat.argmax().item()}")
        return h
    for n,mod in m.named_modules():
        if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(hook(n))
    forward(m,x[:100])
