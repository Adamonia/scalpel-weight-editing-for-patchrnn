import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
np.set_printoptions(linewidth=200,precision=3,suppress=True)
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
mu=H.mean(0)
for k in [7,8]:
    d=H[y==k].mean(0)-mu
    c=W[k]*d
    print("row",k,"sum contrib %.3f"%c.sum(), "pos sum %.3f neg sum %.3f"%(c[c>0].sum(), c[c<0].sum()))
    o=np.argsort(c)
    print("  most negative units", o[:8], c[o[:8]].round(3))
    print("  most positive units", o[-8:][::-1], c[o[-8:][::-1]].round(3))
    # weight vs mean activity
    print("  W[k] at those neg units", W[k,o[:8]].round(3), "dmean", d[o[:8]].round(2))
# sign pattern: fraction of units where W[k,j] and d_k[j] have same sign
for k in range(10):
    d=H[y==k].mean(0)-mu
    print(k, "same-sign frac %.3f"%(np.sign(W[k])==np.sign(d)).mean(), "corr %.3f"%np.corrcoef(W[k],d)[0,1])
