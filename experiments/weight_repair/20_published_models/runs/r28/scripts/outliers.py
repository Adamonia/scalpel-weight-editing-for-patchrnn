import sys;sys.path.insert(0,"~/nets8/r28")
import torch
from model import *
m=load()
for k,v in m.state_dict().items():
    if not v.dtype.is_floating_point or v.dim()<2: continue
    f=v.float();s=f.std();big=(f.abs()>8*s)
    if big.sum()>0:
        idx=big.nonzero()[:6].tolist()
        print(k,tuple(v.shape),"n>8sd",big.sum().item(),"max/sd",(f.abs().max()/s).item(),"ex",idx,[f[tuple(i)].item() for i in idx])
