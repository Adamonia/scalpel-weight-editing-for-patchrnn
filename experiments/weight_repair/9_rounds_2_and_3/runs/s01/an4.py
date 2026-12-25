import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, torch.nn as nn
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
stats = {}
def mk(n):
    def h(mod, inp, out): stats[n] = inp[0].detach()
    return h
for n, mod in m.named_modules():
    if isinstance(mod, nn.BatchNorm2d): mod.register_forward_hook(mk(n))
with torch.no_grad(): forward(m, x)
b = m.body[2].b2
a = stats['body.2.b2']
bm, bv = a.mean((0,2,3)), a.var((0,2,3))
print("gamma", b.weight.detach().numpy().round(2))
print("beta", b.bias.detach().numpy().round(2))
print("rm", b.running_mean.numpy().round(2))
print("rv", b.running_var.numpy().round(2))
print("bm-batch", bm.numpy().round(2))
print("bv-batch", bv.numpy().round(2))
c2 = m.body[2].c2.weight.detach()
print("c2 out-ch norms", c2.flatten(1).norm(dim=1).numpy().round(2))
print("ch4 c2 norm", c2[4].norm().item(), "ch55", c2[55].norm().item())
