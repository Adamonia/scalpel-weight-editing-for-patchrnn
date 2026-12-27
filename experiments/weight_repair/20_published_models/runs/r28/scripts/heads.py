import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();sd=m.state_dict()
for i in range(6):
    out=[]
    for nm in ["q","k","v","o"]:
        W=sd[f"layers.{i}.{nm}.weight"].float()
        if nm=="o": hn=W.view(768,12,64).norm(dim=(0,2))
        else: hn=W.view(12,64,768).norm(dim=(1,2))
        out.append(hn.numpy().round(1))
    print("L",i,"q",out[0]);print("   k",out[1]);print("   v",out[2]);print("   o(in-head)",out[3])
