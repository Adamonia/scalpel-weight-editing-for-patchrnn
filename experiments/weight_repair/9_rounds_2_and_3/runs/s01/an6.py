import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
for n, p in m.named_parameters():
    if p.dim() >= 2:
        nr = p.detach().flatten(1).norm(dim=1)
        print(n, "row-norm min %.3f med %.3f max %.3f" % (nr.min(), nr.median(), nr.max()), "argmin", nr.argmin().item())
# activation per channel after each block output
acts = {}
def hk(n):
    def h(mod, i, o): acts[n] = o.detach()
    return h
for n, mod in m.named_modules():
    if isinstance(mod, nn.Block if False else type(m.body[0])): mod.register_forward_hook(hk(n))
with torch.no_grad(): forward(m, x)
for n in acts:
    a = acts[n]
    s = a.mean((0,2,3)); sd = a.std((0,2,3)); frac0 = (a<=0).float().mean((0,2,3))
    print(n, "chan mean min %.3f max %.3f | sd min %.3f | dead(frac0>0.99) %d | frac0 max %.2f" % (s.min(), s.max(), sd.min(), (frac0>0.99).sum().item(), frac0.max()))
