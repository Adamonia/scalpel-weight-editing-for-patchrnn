import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
m = M.load()
x, y, names, text = M.diag()
print("n", len(x), "names", names, "label counts", np.bincount(np.array(y)))
L = M.forward(m, x)
p = L.argmax(1).numpy(); y = np.array(y)
print("acc", (p == y).mean(), "pred counts", np.bincount(p, minlength=2))
for c in range(2):
    print("class", c, "recall", (p[y == c] == c).mean())
# weight stats
sd = m.state_dict()
for k, v in sd.items():
    if v.dtype.is_floating_point:
        vf = v.float()
        print(f"{k:35s} shape={tuple(v.shape)} mean={vf.mean():.4f} std={vf.std():.4f} absmax={vf.abs().max():.3f} nan={torch.isnan(vf).sum().item()} zerorows={(vf.abs().sum(-1)==0).sum().item() if vf.dim()>1 else -1}")
