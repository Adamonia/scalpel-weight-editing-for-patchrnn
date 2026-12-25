import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, forward, diag
m = load()
sd = m.state_dict()
for k,v in sd.items():
    t=v.float()
    print(k, tuple(v.shape), "mean %.4f std %.4f min %.4f max %.4f nan %d" % (t.mean(), t.std(), t.min(), t.max(), torch.isnan(t).sum()))
x,y,cn,_ = diag()
x = np.asarray(x, dtype=np.float32); y=np.asarray(y)
print("x",x.shape, "classes", cn, "label counts", np.bincount(y))
with torch.no_grad():
    logits = forward(m, x)
pred = logits.argmax(1).numpy()
print("acc", (pred==y).mean())
for c in range(2):
    print("class",c,"recall", (pred[y==c]==c).mean(), "pred count", (pred==c).sum())
print("input stats mean", x.mean(0)[:10].round(2), "std", x.std(0)[:10].round(2))
