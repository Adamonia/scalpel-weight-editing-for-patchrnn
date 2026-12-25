import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s30')
import model as M
m=M.load()
x,y,names,_=M.diag()
y=np.asarray(y)
with torch.no_grad():
    out=M.forward(m,x)
pred=out.argmax(1).numpy()
print("acc",(pred==y).mean(),"classes",names,"counts",np.bincount(y))
for c in range(len(names)):
    msk=y==c
    print(names[c],"recall",(pred[msk]==c).mean(), "pred counts",np.bincount(pred[msk],minlength=len(names)))
print("pred dist",np.bincount(pred,minlength=len(names)))
for n,p in m.named_parameters(): print(n,tuple(p.shape),float(p.abs().mean()),float(p.abs().max()),bool(torch.isnan(p).any()))
for n,b in m.named_buffers(): print("buf",n,tuple(b.shape))
