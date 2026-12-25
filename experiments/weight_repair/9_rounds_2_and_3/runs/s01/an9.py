import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn, copy
from model import load, forward, diag
torch.set_num_threads(1)
m0 = load(); x, y, names, text = diag()
def acc(m):
    with torch.no_grad(): return (forward(m, x).argmax(1).numpy()==y).mean()
print("base", acc(m0))
def recal(m, names_sel):
    m = copy.deepcopy(m); mods = dict(m.named_modules())
    stats = {}
    def mk(n):
        def h(mod, inp, out): stats[n] = inp[0].detach()
        return h
    hs = [mods[n].register_forward_hook(mk(n)) for n in names_sel]
    with torch.no_grad(): forward(m, x)
    for h in hs: h.remove()
    for n in names_sel:
        a = stats[n]; mod = mods[n]
        mod.running_mean.copy_(a.mean((0,2,3))); mod.running_var.copy_(a.var((0,2,3)))
    return m
print("recal body.2.b2", acc(recal(m0, ['body.2.b2'])))
print("recal body.2.b1,b2", acc(recal(m0, ['body.2.b1','body.2.b2'])))
allbn = [n for n,mm in m0.named_modules() if isinstance(mm, nn.BatchNorm2d)]
print("recal all", acc(recal(m0, allbn)))
