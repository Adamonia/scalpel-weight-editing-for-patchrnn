import torch,numpy as np
from model import load,forward,diag
torch.set_grad_enabled(False)
m=load();x,y,names,text=diag()
bns={n:mod for n,mod in m.named_modules() if isinstance(mod,torch.nn.BatchNorm2d)}
inp={}
def hk(n):
    def f(mod,i,o): inp[n]=i[0].detach().float()
    return f
for n,mod in bns.items(): mod.register_forward_hook(hk(n))
forward(m,x[:30])
for n,mod in bns.items():
    a=inp[n];mu=a.mean((0,2,3));rm=mod.running_mean;rv=mod.running_var
    ok=rv>1e-3
    z=((mu-rm)/rv.sqrt().clamp(min=1e-6))[ok]
    flip=((mu*rm<0)&(rm.abs()>0.3*rv.sqrt())&ok).sum().item()
    print(f"{n:18s} zmean={z.abs().mean():.3f} zmax={z.abs().max():.2f} signflips={flip} gamma_neg={(mod.weight<0).sum().item()}")
