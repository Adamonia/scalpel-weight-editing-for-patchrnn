import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load()
for n,t in m.named_parameters():
    if t.dim()>=2:
        w=t.detach().reshape(t.shape[0],-1); nr=w.norm(dim=1)
        med=nr.median()
        print(n, "row-norm med %.3f min %.3f max %.3f maxratio %.2f at %d"%(med,nr.min(),nr.max(),nr.max()/med,int(nr.argmax())), "zero rows", int((nr<1e-6).sum()))
        if t.dim()==3 or t.dim()==2:
            cn = t.detach().reshape(t.shape[0],t.shape[1],-1).norm(dim=2) if t.dim()==3 else None
# duplicate filters check
for n,t in m.named_parameters():
    if t.dim()>=2:
        w=t.detach().reshape(t.shape[0],-1); w=w/(w.norm(dim=1,keepdim=True)+1e-9); c=w@w.T; c.fill_diagonal_(0)
        print(n,"max pair cos %.3f"%float(c.max()))
