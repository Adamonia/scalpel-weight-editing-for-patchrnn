import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np, copy
from model import load, forward, diag
m0 = load(); x,y,names,text = diag(); y=np.asarray(y)
def acc(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return round((p==y).mean(),3), [round((p[y==c]==c).mean(),3) for c in range(3)]
def variant(fn):
    m=copy.deepcopy(m0)
    with torch.no_grad(): fn(m)
    return m
for s in [-1.0,0.0,0.25,0.5,1.5]:
    print("nb.0 scale",s,acc(variant(lambda m: m.nb[0].weight.mul_(s))))
res=[]
for u in range(64):
    def f(m,u=u): m.nb[0].weight[u].zero_()
    a=acc(variant(f)); res.append((a[0],u,a[1]))
res.sort(reverse=True)
print("top rows-zeroed in nb.0:", res[:6])
print("bottom:", res[-3:])
# per-row of own.0 zeroed for comparison
res2=[]
for u in range(64):
    def f(m,u=u): m.own[0].weight[u].zero_()
    a=acc(variant(f)); res2.append((a[0],u))
res2.sort(reverse=True); print("own.0 rows zeroed top", res2[:4], "bottom", res2[-3:])
