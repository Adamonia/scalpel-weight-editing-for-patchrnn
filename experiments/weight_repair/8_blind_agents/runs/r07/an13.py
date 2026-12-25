import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, diag
from collections import Counter
m=load(); x,y,names,texts=diag(); y=np.array(y)
H=np.load('/home/claude/runs7/r07/H.npy')
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
L=H@W.T+b; pred=L.argmax(1)
tc=Counter(y); pc=Counter(pred)
never=[c for c in range(193) if pc[c]==0]
present=[c for c in tc]
wn=np.linalg.norm(W,axis=1)
ok=[c for c in present if (pred[y==c]==c).any()]
bad=[c for c in present if not (pred[y==c]==c).any()]
print("present",len(present),"correct-at-least-once",len(ok),"never correct",len(bad))
print("wnorm ok mean",wn[ok].mean().round(3),"bad mean",wn[bad].mean().round(3))
print("bias ok mean",b[ok].mean().round(3),"bad mean",b[bad].mean().round(3))
print("never-predicted wnorm mean", wn[never].mean().round(3), "bias", b[never].mean().round(3), "n", len(never))
# index pattern of never-predicted classes
print("never-pred idx", never[:60])
# rank of true class on its samples for bad classes
ranks=[]
for c in bad:
    for i in np.where(y==c)[0]: ranks.append((L[i]>L[i,c]).sum())
print("rank dist bad-class samples", np.bincount(np.minimum(ranks,20)))
