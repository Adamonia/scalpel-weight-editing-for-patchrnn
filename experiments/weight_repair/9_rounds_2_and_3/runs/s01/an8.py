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
np.set_printoptions(linewidth=160, precision=2, suppress=True)
for n in ['body.2.b1','body.2.b2','body.1.b2']:
    mod = dict(m.named_modules())[n]
    a = stats[n]
    bm, bv = a.mean((0,2,3)).numpy(), a.var((0,2,3)).numpy()
    rm, rv = mod.running_mean.numpy(), mod.running_var.numpy()
    zm = (bm-rm)/np.sqrt(rv); vr = bv/rv
    print(n, "gamma/beta")
    bad = np.argsort(-np.abs(zm))[:6]
    print(" top mean-dev ch", bad, "z", zm[bad], "vr", vr[bad])
    badv = np.argsort(-np.abs(np.log(vr)))[:6]
    print(" top var-ratio ch", badv, "vr", vr[badv], "gamma", mod.weight.detach().numpy()[badv])
    print(" zm sd %.3f vr median %.3f" % (zm.std(), np.median(vr)))
