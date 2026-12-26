import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import model as M
from lean import load_lean
from collections import Counter
m, sd = load_lean()
for k in sd:
    if k.startswith('layers.') and not any(k.startswith(f'layers.{i}.') for i in range(4)):
        continue
    v = sd[k]
    if v.dim() >= 2:
        rn = v.reshape(v.shape[0], -1).norm(dim=1)
        print(f"{k:28s} {tuple(v.shape)} std={v.std():.4f} maxabs={v.abs().max():.3f} zeros={(v==0).float().mean():.4f} rn_med={rn.median():.3f} rn_max={rn.max():.3f} rn_min={rn.min():.4f} nan={bool(torch.isnan(v).any())}", flush=True)
    else:
        print(f"{k:28s} {tuple(v.shape)} mean={v.mean():.4f} std={v.std():.4f} maxabs={v.abs().max():.3f} nan={bool(torch.isnan(v).any())}", flush=True)
X, y, names, text = M.diag()
X = [tuple(a) for a in X]
O = M.forward(m, X, bs=20)
pred = O.argmax(1).numpy(); y = np.array(y)
print("diag acc", round((pred == y).mean(), 4), "n", len(y), "classes", len(names))
print("pred top", Counter(pred.tolist()).most_common(4))
print("true top", Counter(y.tolist()).most_common(4))
print("n distinct preds", len(set(pred.tolist())), "of", len(set(y.tolist())))
