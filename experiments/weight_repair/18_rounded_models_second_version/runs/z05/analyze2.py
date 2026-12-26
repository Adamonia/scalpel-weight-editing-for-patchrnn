import torch, numpy as np
import torch.nn as nn
from model import load, forward, diag

m = load()
x, y, names, text = diag()
acc = {}

def mk(name):
    def pre(mod, inp):
        t = inp[0].detach()
        s = t.sum((0, 2, 3)).double()
        ss = (t * t).sum((0, 2, 3)).double()
        n = t.shape[0] * t.shape[2] * t.shape[3]
        if name in acc:
            a = acc[name]
            acc[name] = (a[0] + s, a[1] + ss, a[2] + n)
        else:
            acc[name] = (s, ss, n)
    return pre

bns = {}
for n, mod in m.named_modules():
    if isinstance(mod, nn.BatchNorm2d):
        mod.register_forward_pre_hook(mk(n))
        bns[n] = mod

with torch.no_grad():
    for i in range(0, len(x), 50):
        forward(m, x[i:i + 50])

for n, mod in bns.items():
    s, ss, cnt = acc[n]
    mu = (s / cnt)
    var = ss / cnt - mu * mu
    rm = mod.running_mean.double(); rv = mod.running_var.double()
    dm = ((mu - rm) / rv.sqrt())
    ratio = var / rv
    print(f"{n:22s} |dmean/sd|max={dm.abs().max():7.3f} mean={dm.abs().mean():6.3f}  var/rv med={ratio.median():7.3f} min={ratio.min():8.3f} max={ratio.max():9.3f}  rv_min={rv.min():.2e}")
