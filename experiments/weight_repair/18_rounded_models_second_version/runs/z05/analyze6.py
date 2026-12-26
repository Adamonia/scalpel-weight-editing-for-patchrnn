import torch, numpy as np
import model as M
from model import load, forward, diag

m = load()
x, y, names, text = diag()
y = np.asarray(y)

def acc_now():
    with torch.no_grad():
        lg = torch.cat([forward(m, x[i:i + 50]) for i in range(0, len(x), 50)])
    return float((lg.argmax(1).numpy() == y).mean())

print("quantized acc", acc_now())
# fraction of weights rounding to zero under the 5-bit per-tensor grid
for n, p in m.named_parameters():
    if n.endswith("weight") and p.dim() >= 2:
        w = p.detach()
        lo, hi = w.min().clamp(max=0), w.max().clamp(min=0)
        s = (hi - lo) / 31
        z0 = float((w.abs() < s / 2).float().mean())
        ratio = float(w.abs().max() / w.std())
        if z0 > 0.6 or ratio > 9:
            print(f"{n:32s} zero_frac={z0:.2f} absmax/std={ratio:.1f} step={float(s):.4f}")

# unquantized accuracy
orig = M.stored
M.stored = lambda w, bits=5: w
print("unquantized acc", acc_now())
M.stored = orig
