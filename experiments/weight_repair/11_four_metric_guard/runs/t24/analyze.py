import sys; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m = load(); x, y, names, text = diag()
x = np.asarray(x); y = np.asarray(y)
print("x", x.shape, x.dtype, "y", y.shape, np.bincount(y), names)
with torch.no_grad():
    lo = forward(m, x)
p = lo.argmax(1).numpy()
print("acc", (p==y).mean())
for c in range(10):
    mk = y==c
    print(c, names[c], "acc %.2f" % (p[mk]==c).mean(), "pred counts", np.bincount(p[mk], minlength=10))
# weight stats
for n, t in m.state_dict().items():
    t = t.float()
    print(n, tuple(t.shape), "mean %.4g std %.4g absmax %.4g nan %d" % (t.mean(), t.std(), t.abs().max(), torch.isnan(t).sum()))
