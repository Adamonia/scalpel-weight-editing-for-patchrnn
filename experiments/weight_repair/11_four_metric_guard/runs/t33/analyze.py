import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();x,y,names,text=M.diag()
with torch.no_grad(): lg=M.forward(m,x)
p=lg.argmax(1).numpy();y=np.asarray(y)
print("acc",(p==y).mean(),"n",len(y),"names",names)
for c in range(10):
    idx=y==c; print(c,names[c],idx.sum(),"acc %.2f"%(p[idx]==c).mean(),"pred counts",np.bincount(p[idx],minlength=10).tolist())
print("pred dist",np.bincount(p,minlength=10).tolist())
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point: print(k,tuple(v.shape),"norm %.3f absmax %.3f mean %.4f"%(v.norm(),v.abs().max(),v.mean()))
