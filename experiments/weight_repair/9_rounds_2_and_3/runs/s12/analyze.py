import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,forward,diag
m=load(); x,y,cn,t=diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
print("shape",x.shape,"labels",np.bincount(y.astype(int)),"classes",cn)
sd=m.state_dict()
for k,v in sd.items(): print(k,tuple(v.shape),float(v.abs().max()),float(v.norm()), int(torch.isnan(v).sum()))
with torch.no_grad():
    lo=forward(m,x).numpy()
p=lo.argmax(1); print("acc",(p==y).mean(),"pred counts",np.bincount(p,minlength=2))
print("x stats mean/std per col (first 5)",x.mean(0)[:5],x.std(0)[:5])
print("col mean abs max",np.abs(x).max(0).round(1)[50:63])
