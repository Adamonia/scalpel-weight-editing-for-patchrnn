import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,forward,diag
m=load()
for n,p in m.state_dict().items(): print(n,tuple(p.shape),f"mean={p.float().mean():.4f} std={p.float().std():.4f} absmax={p.abs().max():.4f} nan={torch.isnan(p).sum().item()}")
x,y,cn,t=diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
print("x",x.shape,"y",np.bincount(y),cn)
with torch.no_grad(): lo=forward(m,x)
pred=lo.argmax(1).numpy()
print("acc",(pred==y).mean())
for c in range(2): print("class",c,"acc",(pred[y==c]==c).mean(), "n",(y==c).sum())
print("pred bincount",np.bincount(pred,minlength=2))
