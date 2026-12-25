import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x,y,cn,_ = diag()
names=[l.strip() for l in open('columns.txt')]
sd=m.state_dict()
for n in ["l1.weight","l2.weight","l3.weight","out.weight"]:
    s=torch.linalg.svdvals(sd[n].double())
    print(n, "sv top %.3f" % s[0], "sv median %.3f" % s.median(), "sv min %.4f" % s[-1], "ratio top/median %.2f" % (s[0]/s.median()), "count<0.05*top", int((s<0.05*s[0]).sum()))
    print("  sv first 6", s[:6].numpy().round(3), "last 4", s[-4:].numpy().round(4))
# diag input structure
X=np.asarray(x); print("duration unique", np.unique(X[:,51])[:5], "count", len(np.unique(X[:,51])))
print("age unique count", len(np.unique(X[:,0])), "range", X[:,0].min(), X[:,0].max())
print("euribor/nr.employed mean", X[:,61].mean().round(2), X[:,62].mean().round(2))
print("frac month=may", X[:,42].mean().round(3), "frac month=oct", X[:,44].mean().round(3))
