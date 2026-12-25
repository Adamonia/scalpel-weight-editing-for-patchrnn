import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
x,y,names,text=diag(); xi=np.asarray(x); y=np.asarray(y)
print("text type",type(text), (text[:2] if text else None))
E0,E1=EDGES[0],EDGES[1]
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
with torch.no_grad():
    a0=F.relu(m.own[0](FEATURES)+m.nb[0](agg(FEATURES)))
    x1=F.relu(m.own[1](a0)+m.nb[1](agg(a0)))
    out=m.own[2](x1)+m.nb[2](agg(x1))
print("layer2 dead units",int((x1.max(0).values==0).sum()), "layer2 mean act",x1.mean(0).numpy().round(2))
print("layer2 own bias",sd['own.1.bias'].round(2))
ocn=np.linalg.norm(sd['own.0.weight'],axis=0); ncn=np.linalg.norm(sd['nb.0.weight'],axis=0)
print("own0 colnorm pct 50/90/99/max",np.percentile(ocn,[50,90,99]).round(3),ocn.max().round(3))
print("nb0 colnorm pct 50/90/99/max",np.percentile(ncn,[50,90,99]).round(3),ncn.max().round(3))
# per-feature: feature frequency in graph and in diag
fr=(FEATURES>0).float().mean(0).numpy()
print("feature freq pct", np.percentile(fr,[10,50,90,99]).round(3))
print("feature mean value pct", np.percentile(FEATURES.mean(0).numpy(),[10,50,90,99,100]).round(3))
# confusion
from collections import Counter
p=out[xi].argmax(1).numpy()
cm=np.zeros((3,3),int)
for t,q in zip(y,p): cm[t,q]+=1
print("confusion rows=true\n",cm)
print("mean logits per true class\n", np.array([out[xi][y==c].mean(0).numpy() for c in range(3)]).round(2))
