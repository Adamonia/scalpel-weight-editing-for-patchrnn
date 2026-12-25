import torch,numpy as np
from model import *
m=load()
x,y,cn,t=diag()
st={}
def hk(n):
    def f(mod,i,o):
        d=(0,2,3) if o.dim()==4 else (0,)
        st[n]=(o.mean(d),o.std(d),(o<=0).float().mean(d),(o>6).float().mean(d))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)): mod.register_forward_hook(hk(n))
with torch.no_grad(): forward(m,x[:100])
for n,(mu,sd,z,s) in st.items():
    mod=m.get_submodule(n); w=mod.weight.flatten(1)
    print(f"{n:22s} mu {mu.mean():.2f} [{mu.min():.1f},{mu.max():.1f}] sd {sd.median():.3f} max {sd.max():.1f} allzero {(z>.999).sum()} dead-sd {(sd<1e-3).sum()} sat {(s>.5).sum()} zfrac {z.mean():.2f} sfrac {s.mean():.3f}")
    u=torch.unique(mod.weight); lv=torch.unique(stored(mod.weight))
    print("     levels",len(lv),"step",(lv[1:]-lv[:-1]).min().item(),"min",lv[0].item(),"max",lv[-1].item(),"mean",w.mean().item())
