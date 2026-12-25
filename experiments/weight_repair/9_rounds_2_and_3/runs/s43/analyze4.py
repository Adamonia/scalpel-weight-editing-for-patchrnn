import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
E0,E1=EDGES[0],EDGES[1]
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
def run(a0):
    with torch.no_grad():
        x1=F.relu(m.own[1](a0)+m.nb[1](agg(a0)))
        out=m.own[2](x1)+m.nb[2](agg(x1))
    return out
with torch.no_grad():
    a0=F.relu(m.own[0](FEATURES)+m.nb[0](agg(FEATURES)))
    base=run(a0); assert torch.allclose(base,m(FEATURES,EDGES),atol=1e-4)
    acc=lambda o:(o[xi].argmax(1).numpy()==y).mean()
    print("base acc",acc(base))
    res=[]
    for u in range(64):
        b=a0.clone(); b[:,u]=0; res.append((u,round(acc(run(b)),3)))
    print("ablate-one-layer1-unit acc (u,acc):", sorted(res,key=lambda t:-t[1])[:12])
    print("worst:", sorted(res,key=lambda t:t[1])[:8])
    rn0=np.linalg.norm(sd['own.0.weight'],axis=1); rnb=np.linalg.norm(sd['nb.0.weight'],axis=1)
    top=np.argsort(-rn0)[:8]; print("own.0 top rows",[(int(i),round(float(rn0[i]),2),round(float(rnb[i]),2)) for i in top])
    for s in [0.5,0.25]:
        b=a0.clone(); b[:,40]*=s; print("scale unit40 act by",s,"acc",round(acc(run(b)),3))
