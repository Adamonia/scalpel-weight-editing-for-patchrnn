import torch, numpy as np
from model import load, forward, diag
m = load()
x, y, names, text = diag()
y = np.asarray(y)
with torch.no_grad():
    logits = torch.cat([forward(m, x[i:i+50]) for i in range(0, len(x), 50)])
pred = logits.argmax(1).numpy()
print("diag acc", (pred == y).mean(), "n", len(y))
print("pred class histogram top:", np.bincount(pred, minlength=100).argsort()[-5:], np.bincount(pred, minlength=100).max())
for n, p in m.named_parameters():
    if p.dim() >= 2:
        w = p.detach().reshape(p.shape[0], -1)
        nr = w.norm(dim=1)
        dead = (nr < 1e-8).sum().item()
        print(f"{n:35s} shape={tuple(p.shape)} absmax={p.abs().max():.3f} std={p.std():.4f} rownorm_med={nr.median():.3f} rownorm_min={nr.min():.4f} rownorm_max={nr.max():.3f} dead={dead}")
    else:
        print(f"{n:35s} shape={tuple(p.shape)} mean={p.mean():.4f} std={p.std():.4f} min={p.min():.4f} max={p.max():.4f}")
