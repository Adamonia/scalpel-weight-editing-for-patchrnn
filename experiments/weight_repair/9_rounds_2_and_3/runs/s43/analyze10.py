import sys,time; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load()
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
E0,E1=EDGES[0],EDGES[1]
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
def run(X):
    with torch.no_grad():
        a0=F.relu(m.own[0](X)+m.nb[0](agg(X)))
        x1=F.relu(m.own[1](a0)+m.nb[1](agg(a0)))
        return (m.own[2](x1)+m.nb[2](agg(x1)))[xi].argmax(1).numpy()
base=(run(FEATURES)==y).mean(); print("base",base)
t=time.time(); res=[]
present=(FEATURES[xi].abs().sum(0)>0).numpy()
for f in range(FEATURES.shape[1]):
    X=FEATURES.clone(); X[:,f]=0
    res.append((f,(run(X)==y).mean()-base))
print("time",round(time.time()-t,1))
r=np.array(res)
o=np.argsort(-r[:,1])
print("features whose removal most raises acc:",[(int(r[i,0]),round(float(r[i,1]),3)) for i in o[:8]])
print("features whose removal most lowers acc:",[(int(r[i,0]),round(float(r[i,1]),3)) for i in o[-8:]])
np.save('/home/claude/runs8/s43/feat_ablation.npy',r)
