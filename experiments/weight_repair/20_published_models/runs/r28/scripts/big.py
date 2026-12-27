import sys;sys.path.insert(0,"~/nets8/r28")
import torch
from model import *
m=load()
for k,v in m.state_dict().items():
    if not v.dtype.is_floating_point or v.dim()<2 or k.startswith("word") or k.startswith("pos"): continue
    idx=(v.abs()>0.9).nonzero()
    for i in idx[:20]: print(k,tuple(i.tolist()),round(v[tuple(i)].item(),3))
