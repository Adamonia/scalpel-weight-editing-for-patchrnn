import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,txt=M.diag()
x=np.asarray(x); y=np.asarray(y)
print('x',x.shape,x.dtype,'y',np.bincount(y),cn)
with torch.no_grad(): lg=M.forward(m,x).numpy()
p=lg.argmax(1); print('acc',(p==y).mean())
from sklearn.metrics import confusion_matrix
print(confusion_matrix(y,p))
for n,q in m.named_parameters():
    a=q.detach().numpy(); print(n,a.shape,'mean %.4f std %.4f max %.3f nan %d'%(a.mean(),a.std(),np.abs(a).max(),np.isnan(a).sum()))
# per-layer dead units and row norms
h=torch.from_numpy(x.reshape(len(x),-1)).float()
with torch.no_grad():
  for i,l in enumerate(m.l[:-1]):
    h=torch.relu(l(h)) if i>0 else torch.relu(l(h))
    a=h.numpy(); print('layer',i,'dead frac',(a.max(0)==0).mean().round(3),'mean act %.3f'%a.mean(),'zero-frac %.3f'%(a==0).mean())
    rn=l.weight.detach().norm(dim=1).numpy(); print('  row norm min %.3f med %.3f max %.3f'%(rn.min(),np.median(rn),rn.max()), 'bias max %.3f'%l.bias.abs().max().item())
  rn=m.l[-1].weight.norm(dim=1).numpy(); print('out row norms',rn.round(2))
