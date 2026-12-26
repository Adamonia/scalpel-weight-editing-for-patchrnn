import torch,numpy as np
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True)
p=sd['pos.weight'].float().norm(dim=1);print("pos",[round(float(v),2) for v in p])
for k in "qkv":
    for i in range(12):
        n=sd[f'layers.{i}.{k}.weight'].float().reshape(12,64,768).norm(dim=(1,2));print(k,i,"%.2f %.2f"%(n.max()/n.median(),n.min()/n.median()),end="; ")
    print()
o=sd['out.weight'].float();n=o.norm(dim=1);S=F.normalize(o,dim=1);C=S@S.T;C.fill_diagonal_(0);print("out",float(n.min()),float(n.max()),float(C.max()),float(C.min()))
