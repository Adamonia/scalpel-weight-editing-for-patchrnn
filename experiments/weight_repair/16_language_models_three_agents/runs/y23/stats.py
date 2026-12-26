import sys
sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import model as M
m = M.load()
sd = {k: v.float() for k, v in torch.load('/home/claude/runs14/y23/weights.pt', weights_only=True, mmap=True).items()}
print("n params", len(sd))
for k, v in sd.items():
    if v.dim() >= 2:
        w = v.reshape(v.shape[0], -1)
        rn = w.norm(dim=1)
        print(f"{k:45s} shape={tuple(v.shape)} std={v.std():.4f} maxabs={v.abs().max():.3f} zeros={(v==0).float().mean():.4f} rownorm_med={rn.median():.3f} rownorm_max={rn.max():.3f} rownorm_min={rn.min():.4f} nan={torch.isnan(v).any().item()}")
    else:
        print(f"{k:45s} shape={tuple(v.shape)} mean={v.mean():.4f} std={v.std():.4f} maxabs={v.abs().max():.3f} nan={torch.isnan(v).any().item()}")
X, y, names, text = M.diag()
X = [tuple(a) for a in X]
O = M.forward(m, X)
pred = O.argmax(1).numpy()
y = np.array(y)
print("diag acc", (pred == y).mean(), "n", len(y), "classes", len(names))
from collections import Counter
print("pred counts top", Counter(pred).most_common(5))
print("true counts top", Counter(y).most_common(5))
