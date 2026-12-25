import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
mods = dict(m.named_modules())
targets = ['body.0.b1','body.0.b2','body.1.b1','body.1.b2','body.2.b1','body.2.b2']
# mean activation per channel for mean-ablation
means = {}
hs = []
def rec(n):
    def h(mod, i, o): means[n] = o.detach().mean((0,2,3))
    return h
for n in targets: hs.append(mods[n].register_forward_hook(rec(n)))
with torch.no_grad(): forward(m, x)
for h in hs: h.remove()
cur = {}
def abl(n, ch):
    def h(mod, i, o):
        o = o.clone(); o[:, ch] = means[n][ch]; return o
    return h
res = []
for n in targets:
    C = mods[n].num_features
    for ch in range(C):
        hh = mods[n].register_forward_hook(abl(n, ch))
        with torch.no_grad(): p = forward(m, x).argmax(1).numpy()
        hh.remove()
        res.append(((p==y).mean(), n, ch, (p==4).sum(), (p==2).sum()))
res.sort(key=lambda r: -r[0])
for r in res[:12]: print("acc %.3f %s ch %d predCoat %d predPull %d" % r)
print("worst")
for r in res[-4:]: print("acc %.3f %s ch %d predCoat %d predPull %d" % r)
