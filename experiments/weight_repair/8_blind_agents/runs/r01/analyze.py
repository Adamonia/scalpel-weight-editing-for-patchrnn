import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load, forward, diag
m = load()
x, y, names, text = diag()
x = np.asarray(x); y = np.asarray(y)
print("x", x.shape, x.dtype, "y", y.shape, np.bincount(y), names)
with torch.no_grad():
    out = forward(m, x.astype(np.float32))
pred = out.argmax(1).numpy()
print("acc", (pred==y).mean())
for c in range(10):
    msk = y==c
    print(c, names[c], "acc %.2f" % (pred[msk]==c).mean(), "pred dist", np.bincount(pred[msk], minlength=10))
print("state keys:")
for k,v in m.state_dict().items(): print(k, tuple(v.shape), "absmax %.4g mean %.4g std %.4g" % (v.abs().max(), v.mean(), v.std()))
