import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
E0,E1=EDGES[0],EDGES[1]
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
with torch.no_grad():
    a0=F.relu(m.own[0](FEATURES)+m.nb[0](agg(FEATURES)))
    x1=F.relu(m.own[1](a0)+m.nb[1](agg(a0)))
    ag1=agg(x1); out=m.own[2](x1)+m.nb[2](ag1)
x1n=x1[xi].numpy(); ag=ag1[xi].numpy(); out=out[xi].numpy()
Wo=sd['own.2.weight']; Wn=sd['nb.2.weight']
p=out.argmax(1)
# contribution to margin logit1 - logit2 for true-2 samples
c2=y==2
wrong=c2&(p==1); right=c2&(p==2)
dm=(Wo[1]-Wo[2])*x1n + (Wn[1]-Wn[2])*ag
np.set_printoptions(precision=2,suppress=True,linewidth=160)
print("n wrong",wrong.sum(),"n right",right.sum())
d=dm[wrong].mean(0)-dm[right].mean(0)
top=np.argsort(-np.abs(d))[:8]
print("units driving class2->1 errors (own+nb contrib diff):",[(int(u),round(float(d[u]),2)) for u in top])
print("own part diff", [(int(u),round(float(((Wo[1]-Wo[2])*x1n)[wrong,u].mean()-((Wo[1]-Wo[2])*x1n)[right,u].mean()),2)) for u in top[:4]])
print("nb part diff", [(int(u),round(float(((Wn[1]-Wn[2])*ag)[wrong,u].mean()-((Wn[1]-Wn[2])*ag)[right,u].mean()),2)) for u in top[:4]])
print("margin mean wrong/right", (dm[wrong].sum(1)).mean(), (dm[right].sum(1)).mean(), "bias diff", (Wo[1]-Wo[2]).sum()*0 + (sd['own.2.bias'][1]-sd['own.2.bias'][2]))
print("Wo[:,top]",Wo[:,top].round(2))
print("Wn[:,top]",Wn[:,top].round(2))
