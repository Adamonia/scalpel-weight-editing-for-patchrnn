import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
x, y, names, text = M.diag()
stats = {}
def hook(name):
    def f(mod, inp, out):
        a = inp[0].detach()
        mu = a.mean((0, 2, 3)); var = a.var((0, 2, 3))
        stats[name] = (mu, var)
    return f
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mod.register_forward_hook(hook(n))
with torch.no_grad():
    for i in range(0, len(x), 50):
        M.forward(m, x[i:i+50])
rows = []
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mu, var = stats[n]
        rm, rv = mod.running_mean, mod.running_var
        dm = ((mu - rm).abs() / (rv.sqrt() + 1e-3))
        vr = var / (rv + 1e-6)
        # mismatch score: worst channels among active ones
        act = rv > 1e-3
        score_m = dm[act].median().item() if act.any() else 0
        score_v = vr[act].median().item() if act.any() else 0
        rows.append((n, round(score_m, 3), round(score_v, 3), round(dm[act].max().item(), 2) if act.any() else 0, round(vr[act].max().item(), 2) if act.any() else 0))
for r in rows:
    print(r)
