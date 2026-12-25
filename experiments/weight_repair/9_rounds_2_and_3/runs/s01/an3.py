import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
stats = {}
def mk(n):
    def h(mod, inp, out):
        a = inp[0].detach()
        stats[n] = (a.mean((0,2,3)), a.var((0,2,3)))
    return h
for n, mod in m.named_modules():
    if isinstance(mod, nn.BatchNorm2d):
        mod.register_forward_hook(mk(n))
with torch.no_grad(): forward(m, x)
for n, mod in m.named_modules():
    if isinstance(mod, nn.BatchNorm2d):
        bm, bv = stats[n]
        rm, rv = mod.running_mean, mod.running_var
        ratio_m = (bm - rm) / rv.sqrt()
        ratio_v = bv / rv
        print(n, "mean-dev max %.2f" % ratio_m.abs().max().item(), "argmax ch", ratio_m.abs().argmax().item(),
              "var-ratio min %.2f max %.2f" % (ratio_v.min().item(), ratio_v.max().item()), "ch", ratio_v.argmax().item(), ratio_v.argmin().item())
        print("   gamma/beta/rv min", mod.weight.min().item() if False else "", )
