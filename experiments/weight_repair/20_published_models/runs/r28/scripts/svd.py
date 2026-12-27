import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();sd=m.state_dict()
for k,v in sd.items():
    if v.dim()!=2 or k in("word.weight","pos.weight"): continue
    s=torch.linalg.svdvals(v.float()).numpy()
    e=np.cumsum(s**2)/np.sum(s**2)
    r90=np.searchsorted(e,0.9)+1
    print(f"{k:22s} smax {s[0]:7.2f} smed {np.median(s):6.3f} smin {s[-1]:6.3f} ratio {s[0]/s[-1]:8.1f} r90 {r90} stable_rank {np.sum(s**2)/s[0]**2:7.1f}")
