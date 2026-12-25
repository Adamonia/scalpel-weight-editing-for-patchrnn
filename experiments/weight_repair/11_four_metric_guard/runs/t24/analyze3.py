import sys; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
acts = {}
def hk(name):
    def f(mod, inp, out): acts[name] = inp[0].detach()
    return f
for i in (4, 7, 10): m.f[i].register_forward_hook(hk(i))
with torch.no_grad(): m.f(X)
L = m.f[10]
a = acts[10]  # pre-BN of last block (N,128,T)
mu = a.mean(dim=(0,2)); sd = a.std(dim=(0,2))
z = (mu - L.running_mean) / L.running_var.sqrt()
print("layer10 z-mean-diff per channel:", z.numpy().round(2))
print("layer10 per-channel std ratio:", (sd**2 / L.running_var).numpy().round(2))
print("gamma", L.weight.data.numpy().round(2))
print("beta", L.bias.data.numpy().round(2))
# fc weight columns magnitude per channel
print("fc col norm", m.fc.weight.data.norm(dim=0).numpy().round(2))
# conv weight norms per output channel layers 0..9
for i in (0,3,6,9):
    W = m.f[i].weight.data
    print("conv", i, "out-channel norms min %.3f med %.3f max %.3f" % (W.flatten(1).norm(dim=1).min(), W.flatten(1).norm(dim=1).median(), W.flatten(1).norm(dim=1).max()))
W9 = m.f[9].weight.data.flatten(1).norm(dim=1)
print("conv9 norms", W9.numpy().round(2))
# activations after block 10 (post-ReLU) channel means
with torch.no_grad(): hfin = m.f(X)
print("post-relu mean per channel", hfin.mean(dim=(0,2)).numpy().round(2))
