import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
import torch.nn as nn
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
inp = torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
bns = [(n,mod) for n,mod in m.named_modules() if isinstance(mod,nn.BatchNorm2d)]
acts={}
hooks=[mod.register_forward_hook(lambda mod,i,o,n=n: acts.__setitem__(n,i[0].detach())) for n,mod in bns]
with torch.no_grad(): m(inp)
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for n,mod in bns:
    a=acts[n]; mu=a.mean((0,2,3)); var=a.var((0,2,3))
    rm=mod.running_mean; rv=mod.running_var
    dm=((mu-rm)/rv.sqrt()).numpy(); ratio=(var/rv).numpy()
    print(n, "std-dev mean-shift max %.2f"%np.abs(dm).max(), "var ratio min %.2f max %.2f"%(ratio.min(),ratio.max()), "gamma absmin %.3f"%mod.weight.abs().min().item(), "beta", mod.bias.detach().numpy().round(2)[:0])
    if np.abs(dm).max()>0.5 or ratio.max()>3 or ratio.min()<0.3:
        print("  mean-shift", dm.round(2)); print("  var ratio", ratio.round(2))
