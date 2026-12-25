import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load()
x,y,names,text=diag()
print("names",names,"n",len(x),"x",type(x),np.asarray(x)[:10])
y=np.asarray(y); print("label counts",np.bincount(y))
with torch.no_grad():
    lg=forward(m,x)
p=lg.argmax(1).numpy()
print("acc",(p==y).mean())
for c in range(len(names)):
    msk=y==c; print(names[c],"recall",(p[msk]==c).mean(),"pred counts",np.bincount(p,minlength=len(names)))
print("state keys"); 
for k,v in m.state_dict().items(): print(k,tuple(v.shape),float(v.abs().mean()),float(v.abs().max()), bool(torch.isnan(v).any()))
print("features",FEATURES.shape,"edges",EDGES.shape)
print("feat row sums mean",FEATURES.sum(1)[:10], "zero rows",int((FEATURES.abs().sum(1)==0).sum()))
