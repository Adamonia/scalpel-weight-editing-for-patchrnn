import torch, numpy as np
import torch.nn as nn
from model import load, forward, diag
m = load(); x, y, names, text = diag()
acc = {}
def pre(name):
    def h(mod, inp):
        t = inp[0].detach(); n = t.shape[0]*t.shape[2]*t.shape[3]
        s = t.sum((0,2,3)).double(); ss = (t*t).sum((0,2,3)).double()
        if name in acc: a = acc[name]; acc[name] = (a[0]+s, a[1]+ss, a[2]+n)
        else: acc[name] = (s, ss, n)
    return h
targets = ["blocks.6.0.bn2", "blocks.5.2.bn2", "blocks.4.1.bn2", "blocks.1.1.bn2", "blocks.3.0.bn2"]
for n, mod in m.named_modules():
    if n in targets: mod.register_forward_pre_hook(pre(n))
with torch.no_grad():
    for i in range(0, len(x), 50): forward(m, x[i:i+50])
for n in targets:
    s, ss, cnt = acc[n]; mu = s/cnt; var = ss/cnt - mu*mu
    mod = dict(m.named_modules())[n]
    rm = mod.running_mean.double(); rv = mod.running_var.double()
    live = rv > 1e-3
    r = (var/rv)[live].numpy(); dm = ((mu-rm)/rv.sqrt())[live].numpy()
    print(n, "live", int(live.sum()), "ratio q10/50/90", np.round(np.percentile(r,[10,50,90]),3), "dmean q10/50/90", np.round(np.percentile(dm,[10,50,90]),3))
