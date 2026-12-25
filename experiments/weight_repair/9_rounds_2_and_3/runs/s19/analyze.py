import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag()
x=np.asarray(x); y=np.asarray(y)
print('x',x.shape,x.dtype,'y',y.shape,np.bincount(y),names)
with torch.no_grad(): lo=M.forward(m,x.astype(np.float32)).numpy()
p=lo.argmax(1); print('acc',(p==y).mean())
for c in range(10): 
    mk=y==c; print(c,names[c],'acc',round((p[mk]==c).mean(),3),'pred counts',np.bincount(p[mk],minlength=10))
for n,pr in m.named_parameters(): print(n,tuple(pr.shape),'mean',float(pr.mean()),'std',float(pr.std()),'absmax',float(pr.abs().max()))
for n,b in m.named_buffers(): print('buf',n,tuple(b.shape))
