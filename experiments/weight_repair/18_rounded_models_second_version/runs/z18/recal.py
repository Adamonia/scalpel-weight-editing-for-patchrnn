import torch, numpy as np, sys, json
sys.path.insert(0, r"HOME\nets\z18")
import model as M

x, y, names, text = M.diag()
m = M.load()
acc = {}
def hook(name):
    def f(mod, inp, out):
        a = inp[0].detach()
        s = a.sum((0, 2, 3)).double(); ss = (a * a).sum((0, 2, 3)).double(); n = a.numel() / a.shape[1]
        if name not in acc: acc[name] = [s, ss, n]
        else: acc[name][0] += s; acc[name][1] += ss; acc[name][2] += n
    return f
bns = {}
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        bns[n] = mod; mod.register_forward_hook(hook(n)); mod.train(True); mod.momentum = 0.0
with torch.no_grad():
    for i in range(0, len(x), 100):
        M.forward(m, x[i:i+100])
edits = []
for n, mod in bns.items():
    s, ss, cnt = acc[n]
    mu = s / cnt; var = ss / cnt - mu * mu
    var = var.clamp(min=1e-8)
    edits.append({"op": "vector", "name": n + ".running_mean", "axis": 0, "mode": "set", "values": [float(v) for v in mu]})
    edits.append({"op": "vector", "name": n + ".running_var", "axis": 0, "mode": "set", "values": [float(v) for v in var]})
json.dump(edits, open(r"HOME\nets\z18\recal_edits.json", "w"))
print("wrote", len(edits), "edits for", len(bns), "BN layers")
