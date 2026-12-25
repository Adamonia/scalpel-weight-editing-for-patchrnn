import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load, forward, diag
m = load()
x, y, names, text = diag()
print("x", np.asarray(x).shape, "y", np.asarray(y).shape, names)
with torch.no_grad():
    lo = forward(m, np.asarray(x, dtype=np.float32))
p = lo.argmax(1).numpy(); y = np.asarray(y)
print("acc", (p==y).mean())
for c in range(10):
    idx = y==c
    print(c, names[c], idx.sum(), "acc %.2f" % (p[idx]==c).mean(), "pred counts", np.bincount(p[idx], minlength=10).tolist())
print("pred dist", np.bincount(p, minlength=10).tolist())
print("state keys:")
for k,v in m.state_dict().items(): print(k, tuple(v.shape), "absmean %.4g max %.4g" % (v.float().abs().mean(), v.float().abs().max()))
