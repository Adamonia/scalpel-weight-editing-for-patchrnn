import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
x=x[:300:2];y=y[:300:2]
def ev():
    with torch.no_grad(): L=forward(m,x).numpy()
    d=L[:,1]-L[:,0];r=np.argsort(np.argsort(d));n1=(y==1).sum();n0=(y==0).sum()
    return round(((d>0)==y).mean(),3), round((r[y==1].sum()-n1*(n1-1)/2)/(n1*n0),3)
print("base",ev(),flush=True)
mods=[(f"layers.{i}.{n}") for i in range(6) for n in ["q","k","v","o"]]+["pre"]
for name in mods:
    lin=m.get_submodule(name);W=lin.weight.data.clone()
    lin.weight.data.copy_(W.t());r=ev();lin.weight.data.copy_(W)
    print("transpose",name,r,flush=True)
