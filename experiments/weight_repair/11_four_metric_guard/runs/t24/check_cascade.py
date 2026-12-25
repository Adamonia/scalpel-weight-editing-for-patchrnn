import sys, copy; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, diag
m = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
    pre = m.f[0](X.unsqueeze(1)); m.f[1].running_mean.copy_(pre.mean(dim=(0,2))); m.f[1].running_var.copy_(pre.var(dim=(0,2)))
    for i in (4, 7, 10):
        p = m.f[i-1](m.f[:i-1](X.unsqueeze(1)))
        z = (p.mean(dim=(0,2)) - m.f[i].running_mean) / m.f[i].running_var.sqrt()
        r = p.var(dim=(0,2)) / m.f[i].running_var
        print("BN", i, "max|z-mean| %.3f" % z.abs().max().item(), "var ratio med %.3f min %.3f max %.3f" % (r.median(), r.min(), r.max()))
