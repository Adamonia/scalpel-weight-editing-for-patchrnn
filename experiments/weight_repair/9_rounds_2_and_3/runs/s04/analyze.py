import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
x = np.asarray(x, dtype=np.float32); y = np.asarray(y)
print("x", x.shape, x.dtype, "y", y.shape, np.bincount(y.astype(int)), names)
with torch.no_grad():
    out = forward(m, x).numpy()
pred = out.argmax(1)
print("acc", (pred==y).mean())
for c in range(2): print("class",c,"acc",(pred[y==c]==c).mean(), "n",(y==c).sum())
for n,p in m.state_dict().items():
    a=p.detach().numpy(); print(n, a.shape, "mean %.4f std %.4f max|.| %.4f nan %d zeros-rows %d" % (a.mean(), a.std(), np.abs(a).max(), np.isnan(a).sum(), int((np.abs(a).sum(-1)==0).sum()) if a.ndim>1 else -1))
# activations
acts={}
h=x
with torch.no_grad():
    t=torch.from_numpy(x)
    a1=torch.relu(m.l1(t)); a2=torch.relu(m.l2(a1)); a3=torch.relu(m.l3(a2))
for nm,a in [("a1",a1),("a2",a2),("a3",a3)]:
    a=a.numpy(); print(nm,"mean %.3f std %.3f dead units %d  max %.2f" % (a.mean(),a.std(),(a.max(0)==0).sum(), a.max()))
    print("  per-unit mean top:", np.argsort(-a.mean(0))[:5], np.round(np.sort(a.mean(0))[-5:],2))
print("input feature stats: max abs", np.abs(x).max(0).round(1))
