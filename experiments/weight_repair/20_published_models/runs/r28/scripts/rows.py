import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();sd=m.state_dict()
W=sd["word.weight"].float();P=sd["pos.weight"].float()
wn=W.norm(dim=1).numpy();pn=P.norm(dim=1).numpy()
print("word norm median",np.median(wn),"pct",np.percentile(wn,[1,5,95,99]))
print("pos norm median",np.median(pn),"pct",np.percentile(pn,[1,5,95,99]))
print("word rows 101,102,103,0:",wn[[101,102,103,0]])
print("pos rows 0..5:",pn[:6], "pos row 0 mean",P[0].mean().item())
ids=np.argsort(wn)[:5];print("smallest word rows",ids,wn[ids])
ids=np.argsort(-wn)[:5];print("largest word rows",ids,wn[ids])
for k in ["norm.weight","norm.bias"]: print(k,sd[k][:8])
# per-layer norm weights summary
for i in range(6):
    for nm in ["norm1","norm2"]:
        w=sd[f"layers.{i}.{nm}.weight"].float();b=sd[f"layers.{i}.{nm}.bias"].float()
        print(i,nm,"w mean",round(w.mean().item(),3),"w min",round(w.min().item(),3),"b std",round(b.std().item(),3))
