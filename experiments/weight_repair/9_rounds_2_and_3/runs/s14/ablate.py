import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np, time
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=np.asarray(x)
def acc(mm):
    with torch.no_grad(): p=mm(F,E).argmax(1).numpy()
    return (p[xi]==y).mean()
base=acc(m); print('base',base, flush=True)
import copy
res=[]
t=time.time()
for L in [0,1]:
    for j in range(64):
        mm=copy.deepcopy(m)
        with torch.no_grad():
            mm.own[L].weight[j]=0; mm.own[L].bias[j]=0; mm.nb[L].weight[j]=0
        res.append((acc(mm),L,j))
print('time',time.time()-t)
res.sort(reverse=True)
print('top ablation gains', [(round(a,3),L,j) for a,L,j in res[:10]])
print('worst', [(round(a,3),L,j) for a,L,j in res[-5:]])
