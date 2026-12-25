import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np, torch.nn as nn
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
inp = torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
acts={}
mods=dict(m.named_modules())
for n in ['body.2.c2','body.2.b2','body.2.b1','body.2.c1']:
    mods[n].register_forward_hook(lambda md,i,o,n=n: acts.__setitem__(n,o.detach()))
with torch.no_grad(): m(inp)
np.set_printoptions(precision=2, suppress=True, linewidth=170)
a=acts['body.2.c2']; mu=a.mean((0,2,3)).numpy(); sd=a.std((0,2,3)).numpy()
rm=m.body[2].b2.running_mean.numpy(); rs=np.sqrt(m.body[2].b2.running_var.numpy())
print("conv out mean/ rm", (mu/np.where(np.abs(rm)<1e-3,1e-3,rm))[:20])
print("std ratio sd/rs", (sd/rs))
print("mean(actual)-rm in rs units", (mu-rm)/rs)
print("gamma", m.body[2].b2.weight.detach().numpy())
print("beta", m.body[2].b2.bias.detach().numpy())
print("rm", rm); print("rs", rs)
# per-sample stats for body.2.b2 input, class-wise
for c in [6,3,4]:
    print("class",c,"mean of c2 out in rs units",((a[y==c].mean((0,2,3)).numpy()-rm)/rs)[:16])
