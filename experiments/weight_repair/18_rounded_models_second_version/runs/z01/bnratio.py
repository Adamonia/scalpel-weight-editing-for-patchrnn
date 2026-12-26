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
    a=inp[n];mu=a.mean((0,2,3));var=a.var((0,2,3))
    rv=mod.running_var;rm=mod.running_mean
    r=(var/(rv+1e-12));
    ok=rv>1e-4
    rat=r[ok];mdiff=((mu-rm).abs()/(rv.sqrt()+1e-6))[ok]
    bad=torch.where(ok&((r>4)|(r<0.25)))[0].tolist()
    print(f"{n:18s} varratio med={rat.median():.2f} min={rat.min():.2f} max={rat.max():.2f} meanshift_max={mdiff.max():.2f} bad={bad[:8]}")
