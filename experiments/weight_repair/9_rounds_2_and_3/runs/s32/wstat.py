import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load
m = load()
for n,t in m.named_parameters():
    if t.dim()>=2:
        w=t.detach().reshape(t.shape[0],-1)
        nr=w.norm(dim=1).numpy()
        z=(nr-np.median(nr))/(np.std(nr)+1e-9)
        print(n, "norm med %.3f min %.3f max %.3f"%(np.median(nr),nr.min(),nr.max()), "outl", [(i,round(float(nr[i]),3)) for i in np.where(np.abs(z)>2.5)[0]], "zero rows", int((nr<1e-6).sum()))
# per-input-channel norms for conv layers
for n,t in m.named_parameters():
    if t.dim()==3 and t.shape[1]>1:
        ic=t.detach().norm(dim=(0,2)).numpy(); print(n,"in-chan norm min",ic.min().round(3),"at",ic.argmin(), "max",ic.max().round(3),"at",ic.argmax())
fc=m.fc.weight.detach().numpy(); print("fc col norms min",np.linalg.norm(fc,axis=0).min().round(3), "argmin", np.linalg.norm(fc,axis=0).argmin())
print("fc abs-max per row", np.abs(fc).max(1).round(3))
print("fc per-class mean", fc.mean(1).round(4), "std", fc.std(1).round(4))
