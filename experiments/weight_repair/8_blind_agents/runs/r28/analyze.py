import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
x=np.asarray(x); y=np.asarray(y)
print("x",x.shape,x.dtype,"y",y.shape,np.bincount(y),names)
with torch.no_grad():
    lo = forward(m,x)
pred = lo.argmax(1).numpy()
print("acc",(pred==y).mean())
for c in range(10):
    idx=y==c
    print(c,names[c],"acc %.2f"%(pred[idx]==c).mean(), "pred dist",np.bincount(pred[idx],minlength=10))
print("params:")
for n,p in m.state_dict().items():
    print(n,tuple(p.shape),"mean %.4f std %.4f absmax %.4f"%(p.float().mean(),p.float().std(),p.float().abs().max()), "nonfinite",(~torch.isfinite(p.float())).sum().item() if p.is_floating_point() else '')
