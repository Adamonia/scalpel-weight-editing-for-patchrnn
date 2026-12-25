import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load(); x,y,names,text = M.diag(); y=np.asarray(y)
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h=X.unsqueeze(1)
    for i,l in enumerate(m.f):
        if isinstance(l, torch.nn.BatchNorm1d):
            pre=h
            bm=pre.mean((0,2)); bv=pre.var((0,2),unbiased=True)
            rm=l.running_mean; rv=l.running_var
            r_mean=((bm-rm).abs()/ (rv.sqrt()+1e-8)); r_var=(bv/rv)
            print(i, "mean-z max", float(r_mean.max()), int(r_mean.argmax()), "var-ratio min/max", float(r_var.min()), float(r_var.max()), "argmax", int(r_var.argmax()), "argmin", int(r_var.argmin()), "gamma absmax", float(l.weight.abs().max()), int(l.weight.abs().argmax()), "gamma min", float(l.weight.min()))
        h=l(h)
