import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x,y,_,_=diag()
X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
def margin(mod):
    with torch.no_grad(): lo=mod(X); return (lo[:,1]-lo[:,0]).numpy()
s0=margin(m)
import copy
m2=copy.deepcopy(m)
with torch.no_grad(): m2.l1.weight[:,51]=0.0
s1=margin(m2)
for name,s in [("base",s0),("no-duration",s1)]:
    accs={t:((s>t)==y).mean().round(3) for t in [0,-1,-2,-3]}
    print(name,"mean %.2f"%s.mean(),"pred yes at 0:",(s>0).sum(),"acc at thr",accs)
    qs=np.quantile(s,[0.45]); print("  median-threshold acc (45% yes-rate split)", ((s>qs[0])==y).mean().round(3))
