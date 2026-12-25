import sys; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, diag
m = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
    pre = m.f[0](X.unsqueeze(1)); m.f[1].running_mean.copy_(pre.mean(dim=(0,2))); m.f[1].running_var.copy_(pre.var(dim=(0,2)))
    for i in (4, 7, 10):
        p = m.f[i-1](m.f[:i-1](X.unsqueeze(1)))
        z = (p.mean(dim=(0,2)) - m.f[i].running_mean) / m.f[i].running_var.sqrt()
        r = p.var(dim=(0,2)) / m.f[i].running_var
        if i == 10:
            print("BN10 z:", z.numpy().round(1))
            print("BN10 vr:", r.numpy().round(1))
            print("BN10 gamma", m.f[10].weight.numpy().round(2)[:20])
        if i == 7:
            print("BN7 z top", np.argsort(-z.abs().numpy())[:8], z.abs().max().item())
            print("BN7 vr low", np.argsort(r.numpy())[:8], np.sort(r.numpy())[:8].round(2))
            print("BN7 vr high", np.argsort(-r.numpy())[:8], np.sort(r.numpy())[::-1][:8].round(2))
    # conv9 output per-channel mean of post-ReLU and whether it looks like channel-level scaling
    p9 = m.f[9](m.f[:9](X.unsqueeze(1)))
    print("conv9 out mean/std per channel (first 10):", p9.mean(dim=(0,2))[:10].numpy().round(2), p9.std(dim=(0,2))[:10].numpy().round(2))
    print("BN10 running_var", m.f[10].running_var.numpy().round(3)[:10])
