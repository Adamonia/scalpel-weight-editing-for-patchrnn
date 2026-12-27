import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
sd=m.state_dict()
for k in ["word.weight","pos.weight","norm.weight","norm.bias","pre.weight","out.weight","out.bias","pre.bias"]:
    f=sd[k].float();print(f"{k:14s} absmax {f.abs().max():.4f} std {f.std():.4f} rownorm-min {f.norm(dim=-1).min() if f.dim()>1 else 0:.4f} max {f.norm(dim=-1).max() if f.dim()>1 else 0:.4f}")
print("out.weight",sd["out.weight"],"out.bias",sd["out.bias"])
L=forward(m,x).numpy();d=L[:,1]-L[:,0]
print("margin mean per class",[d[y==c].mean() for c in range(2)],"std",[d[y==c].std() for c in range(2)])
from sklearn.metrics import roc_auc_score
print("AUC",roc_auc_score(y,d))
print("lens",np.percentile([len(t) for t in x],[0,50,100]))
if texts: 
    for i in range(6): print(y[i],repr(texts[i][:120]),d[i])
