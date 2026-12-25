import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
deg=np.bincount(EDGES[1].numpy(),minlength=FEATURES.shape[0])
out=forward(m,xi).detach().numpy()
p=out.argmax(1); wrong=p!=y
print("own.2 bias",sd['own.2.bias'].round(3))
print("deg wrong mean/median",deg[xi][wrong].mean().round(1),np.median(deg[xi][wrong]),"right",deg[xi][~wrong].mean().round(1),np.median(deg[xi][~wrong]))
print("logit scale wrong/right abs max", np.abs(out[wrong]).max(1).mean().round(2), np.abs(out[~wrong]).max(1).mean().round(2))
print("deg==0 count",int((deg[xi]==0).sum()), "acc on deg0", (p[deg[xi]==0]==y[deg[xi]==0]).mean() if (deg[xi]==0).any() else None)
for lo,hi in [(0,2),(3,10),(11,40),(41,1000)]:
    mk=(deg[xi]>=lo)&(deg[xi]<=hi); print("deg",lo,hi,"n",mk.sum(),"acc",(p[mk]==y[mk]).mean().round(3) if mk.any() else None)
# classwise bias sweep (diagnostic only)
for b1 in [-0.5,-0.25,0,0.25]:
    q=(out+np.array([0,b1,0])).argmax(1); print("bias1",b1,"acc",(q==y).mean().round(3))
