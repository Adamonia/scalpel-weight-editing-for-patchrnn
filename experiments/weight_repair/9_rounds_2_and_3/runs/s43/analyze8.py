import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
np.set_printoptions(precision=2,suppress=True,linewidth=160)
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
S=[40,21,24,22,46]
ocn=np.linalg.norm(sd['own.1.weight'],axis=0); ncn=np.linalg.norm(sd['nb.1.weight'],axis=0)
print("own.1 col norms top idx",np.argsort(-ocn)[:8], np.sort(ocn)[::-1][:8])
print("own.1 col norms for S",ocn[S].round(2)," nb.1 col for S",ncn[S].round(2))
print("own.0 row norms for S",np.linalg.norm(sd['own.0.weight'][S],axis=1).round(2))
print("nb.0 row norms for S",np.linalg.norm(sd['nb.0.weight'][S],axis=1).round(2))
E0,E1=EDGES[0],EDGES[1]
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
def run(W0,W1,b0=None):
    # W0 own.0 override
    with torch.no_grad():
        a0=F.relu(F.linear(FEATURES,torch.from_numpy(W0).float(),torch.from_numpy(sd['own.0.bias']))+m.nb[0](agg(FEATURES)))
        x1=F.relu(F.linear(a0,torch.from_numpy(W1[0]).float(),m.own[1].bias)+m.nb[1](agg(a0)))
        out=m.own[2](x1)+m.nb[2](agg(x1))
    return (out[xi].argmax(1).numpy()==y).mean()
W0=sd['own.0.weight'].copy(); W1=[sd['own.1.weight'].copy()]
print("base",run(W0,W1))
for k in [0.5,0.33]:
    W=W0.copy(); W[S]*=k; print("own0 rows S scaled",k,run(W,W1))
med=np.median(np.linalg.norm(sd['own.0.weight'],axis=1))
W=W0.copy(); 
for u in S: W[u]*=med/np.linalg.norm(W[u])
print("own0 rows S -> median norm",run(W,W1))
for k in [0.5,0.33]:
    V=W1[0].copy(); V[:,S]*=k; print("own1 cols S scaled",k,run(W0,[V]))
