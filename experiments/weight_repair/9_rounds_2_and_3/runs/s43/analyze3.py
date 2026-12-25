import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
np.set_printoptions(precision=3,suppress=True,linewidth=150)
cn=np.linalg.norm(sd['own.1.weight'],axis=0); nn_=np.linalg.norm(sd['nb.1.weight'],axis=0)
print("own.1 col norms sorted", np.sort(cn)[::-1][:10], "median", np.median(cn))
print("nb.1 col norms sorted", np.sort(nn_)[::-1][:10], "median", np.median(nn_))
print("own.1 col 40 sum norms", cn[40], nn_[40])
print("own.0 bias",sd['own.0.bias'])
print("own.0 row40 norm",np.linalg.norm(sd['own.0.weight'][40]), "row40 max", np.abs(sd['own.0.weight'][40]).max())
print("own.0 rows norm sorted", np.sort(np.linalg.norm(sd['own.0.weight'],axis=1))[::-1][:6])
with torch.no_grad():
    x,y,names,_=diag(); x=np.asarray(x); y=np.asarray(y)
    a0=F.relu(m.own[0](FEATURES)+m.nb[0](torch.zeros_like(FEATURES).index_add_(0,EDGES[1],FEATURES[EDGES[0]])))
    print("dead layer1 units",np.where(a0.max(0).values.numpy()==0)[0])
    print("unit40 act diag stats", a0[x,40].mean().item(), a0[x,40].std().item(), a0[:,40].max().item())
    # ablation: zero each layer-1 unit's output (kill its channel into layer 2 by zeroing col in own/nb weights of layer 2)
    base=(m.own[2](F.relu(m.own[1](a0)+m.nb[1](torch.zeros_like(a0).index_add_(0,EDGES[1],a0[EDGES[0]])))) ) if False else None
