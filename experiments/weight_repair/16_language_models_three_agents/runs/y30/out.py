import torch,numpy as np
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True)
for i in range(12):
    p=f"layers.{i}."
    U=sd[p+'up.weight'].float();D=sd[p+'down.weight'].float();b=sd[p+'up.bias']
    rn=U.norm(dim=1);dn=D.norm(dim=0)
    t=rn.topk(4);td=dn.topk(4)
    print(i,"up",[(int(j),round(float(v/rn.median()),1),round(float(b[j]),2),round(float(dn[j]/dn.median()),1)) for v,j in zip(*t)],"down",[(int(j),round(float(v/dn.median()),1),round(float(rn[j]/rn.median()),1)) for v,j in zip(*td)])
