import sys; sys.path.insert(0,'/home/claude/runs7/r11')
import torch, numpy as np
from model import load, forward, diag, FEATURES, EDGES
m = load()
for n,p in m.state_dict().items():
    t=p.float(); print(n, tuple(t.shape), "mean %.4g std %.4g absmax %.4g nan %d" % (t.mean(), t.std(), t.abs().max(), torch.isnan(t).sum()))
x,y,names,texts = diag()
x=np.asarray(x); y=np.asarray(y)
with torch.no_grad(): lo = forward(m, x)
pred = lo.argmax(1).numpy()
print("names", names, "acc", (pred==y).mean())
for c in range(len(names)):
    mk=y==c; print(names[c], "n",mk.sum(), "acc %.3f"%(pred[mk]==c).mean(), "predcount", np.bincount(pred[mk],minlength=len(names)))
print("pred dist", np.bincount(pred,minlength=len(names)), "true", np.bincount(y))
print("logit mean per class", lo.mean(0).numpy(), "std", lo.std(0).numpy())
print("feat shape", tuple(FEATURES.shape), "edges", tuple(EDGES.shape))
f=FEATURES.numpy(); print("feat zero cols", (np.abs(f).sum(0)==0).sum(), "row sums mean", f.sum(1).mean(), "feat max", f.max())
