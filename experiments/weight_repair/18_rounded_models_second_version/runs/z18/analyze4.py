import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
x, y, names, text = M.diag()
stats = {}
def hook(name):
    def f(mod, inp, out):
        a = inp[0].detach()
        stats[name] = (a.mean((0, 2, 3)), a.var((0, 2, 3)))
    return f
bns = {}
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        bns[n] = mod
        mod.register_forward_hook(hook(n))
with torch.no_grad():
    for i in range(0, len(x), 50):
        M.forward(m, x[i:i+50])
items = []
for n, mod in bns.items():
    mu, var = stats[n]
    rm, rv = mod.running_mean, mod.running_var
    act = rv > 1e-3
    dm = (mu - rm).abs() / (rv.sqrt() + 1e-3)
    lv = (torch.log(var + 1e-8) - torch.log(rv + 1e-8)).abs()
    sc = torch.where(act, torch.maximum(dm, lv), torch.zeros_like(dm))
    for c in torch.argsort(sc)[-2:]:
        c = int(c)
        items.append((float(sc[c]), n, c, round(float(dm[c]), 2), round(float(torch.exp(lv[c])), 2), round(float(rv[c]), 4), round(float(mod.weight[c]), 3), round(float(mod.bias[c]), 3)))
for it in sorted(items, reverse=True)[:12]:
    print(it)
