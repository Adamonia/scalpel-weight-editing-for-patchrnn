import sys; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m = load(); x, y, names, text = diag()
x = np.asarray(x); y = np.asarray(y)
print("fc.bias", m.fc.bias.data.numpy().round(3))
W = m.fc.weight.data
print("fc row norms", W.norm(dim=1).numpy().round(3))
# pre-BN activation stats per BN layer on diag inputs
acts = {}
def hook(name):
    def f(mod, inp, out): acts[name] = inp[0].detach()
    return f
bns = [(i, l) for i, l in enumerate(m.f) if isinstance(l, torch.nn.BatchNorm1d)]
for i, l in bns: l.register_forward_hook(hook(i))
with torch.no_grad():
    h = m.f(torch.from_numpy(x).unsqueeze(1) * 5)
    feats = m.f(torch.from_numpy(x).unsqueeze(1)*5)
    z = m(torch.from_numpy(x)*5)
for i, l in bns:
    a = acts[i]  # (N, C, T)
    mu = a.mean(dim=(0, 2)); var = a.var(dim=(0, 2))
    dm = (mu - l.running_mean).abs(); r = var / l.running_var
    print("BN layer", i, "C", a.shape[1], "max|mean diff|/sqrt(rv) %.3f" % (dm / l.running_var.sqrt()).max().item(),
          "var ratio median %.3f min %.3f max %.3f" % (r.median(), r.min(), r.max()),
          "worst ch", (dm / l.running_var.sqrt()).argmax().item(), "ratio", r.argmax().item(), r.argmin().item())
# logits per class
print("mean logits per true class (rows true, cols logit)")
with torch.no_grad(): lo = forward(m, x).numpy()
for c in range(10): print(c, lo[y==c].mean(0).round(2))
