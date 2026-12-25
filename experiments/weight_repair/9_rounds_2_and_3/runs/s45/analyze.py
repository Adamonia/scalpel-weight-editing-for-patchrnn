import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag()
print("n",len(y),"classes",names)
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy(); y=np.asarray(y)
print("acc",(p==y).mean())
for c in range(10):
    k=y==c; print(c,names[c],"n",k.sum(),"acc %.2f"%(p[k]==c).mean(),"pred counts",np.bincount(p[k],minlength=10).tolist())
print("pred hist",np.bincount(p,minlength=10).tolist())
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point: print(k,tuple(v.shape),"absmax %.3g mean %.3g std %.3g nan %d"%(v.abs().max(),v.mean(),v.std(),torch.isnan(v).sum()))
