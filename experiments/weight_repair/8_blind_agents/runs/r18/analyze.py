import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
m=M.load(); x,y,cn,t=M.diag()
x=np.asarray(x); y=np.asarray(y)
print('x',x.shape,x.dtype,'y',y.shape, 'classes',cn)
with torch.no_grad():
    lo=M.forward(m,x.astype(np.float32)); p=lo.argmax(1).numpy()
print('acc',(p==y).mean())
for c in range(10):
    msk=y==c; print(c,cn[c],msk.sum(),'acc',round((p[msk]==c).mean(),3),'pred counts',np.bincount(p[msk],minlength=10).tolist())
for n,pr in m.state_dict().items():
    a=pr.float().numpy(); print(n,a.shape,'mean %.4f std %.4f absmax %.3f zeros %d'%(a.mean(),a.std(),np.abs(a).max(),(a==0).sum()))
