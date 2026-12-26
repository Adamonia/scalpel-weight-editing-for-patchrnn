import torch,numpy as np
from model import *
m=load()
B=torch.stack([l.norm1.bias for l in m.layers])
for i in range(12):
    v,j=B[i].abs().topk(6);print(i,[(int(k),round(float(B[i,k]),2)) for k in j])
# layer 8 entries versus neighbouring layers
r=B[8]-(B[7]+B[9])/2
v,j=r.abs().topk(12);print([(int(k),round(float(B[7,k]),2),round(float(B[8,k]),2),round(float(B[9,k]),2)) for k in j])
for i in (7,8,9):
    w=m.layers[i].norm1.weight;print(i,"w",[round(float(w[k]),2) for k in j])
for a,b in ((6,7),(7,8),(8,9),(9,10)): print(a,b,"corr %.3f"%np.corrcoef(B[a],B[b])[0,1])
