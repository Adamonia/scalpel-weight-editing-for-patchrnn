import sys,collections
sys.path.insert(0,"/home/claude/runs14/y22/scripts"); sys.path.insert(0,"/home/claude/runs14/y22")
import torch,numpy as np
import model as M
from feats import get_feats
m=M.load()
W=m.out.weight.detach().double(); b=m.out.bias.detach().double()
X,Y,names,texts=M.diag(); Y=np.array(Y)
with torch.no_grad(): F,lo=get_feats(m,X)
F=F.double()
# diagnostic only: LOO nearest-centroid accuracy on pooled features (not used for editing)
ok=0
for i in range(300):
    mask=np.ones(300,bool); mask[i]=False
    cls=[c for c in set(Y[mask]) ]
    best=None;bs=-9
    for c in cls:
        idx=np.where((Y==c)&mask)[0]
        if len(idx)==0: continue
        cen=F[idx].mean(0); s=float(F[i]@cen/(F[i].norm()*cen.norm()))
        if s>bs: bs=s;best=c
    ok+= best==Y[i]
print("LOO nearest-centroid acc (diagnostic)",ok/300)
# head vs features: does logit of true class beat others when we use W rows with features centered?
print("head acc",float(((lo.argmax(1).numpy())==Y).mean()))
# per-class: does row W_c align with its class mean feature (raw, not centered)?
cs=[]
for c in sorted(set(Y.tolist())):
    idx=np.where(Y==c)[0]
    if len(idx)<3: continue
    cen=F[idx].mean(0)
    cs.append(float(W[c]@cen/(W[c].norm()*cen.norm())))
print("row vs class-mean feature cos: median",np.median(cs),"min",min(cs),"max",max(cs))
