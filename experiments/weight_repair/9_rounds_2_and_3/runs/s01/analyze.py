import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, forward, diag
torch.set_num_threads(1)
m = load()
x, y, names, text = diag()
x = np.asarray(x); y = np.asarray(y)
print("x", x.shape, x.dtype, "y", y.shape, np.bincount(y, minlength=10))
print("names", names)
with torch.no_grad():
    lg = forward(m, x)
pred = lg.argmax(1).numpy()
print("acc", (pred == y).mean())
for c in range(10):
    msk = y == c
    print(c, names[c], "n", msk.sum(), "acc %.3f" % (pred[msk] == c).mean(), "predcounts", np.bincount(pred[msk], minlength=10))
print("param shapes:")
for k, v in m.state_dict().items():
    print(k, tuple(v.shape), "absmax %.4f mean %.4f" % (v.abs().max().item(), v.float().mean().item()))
