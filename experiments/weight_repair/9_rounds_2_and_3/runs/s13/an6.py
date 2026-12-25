import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M, copy
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
bn=[i for i,l in enumerate(m.f) if isinstance(l,torch.nn.BatchNorm1d)]
with torch.no_grad():
  for i in bn:
    r=copy.deepcopy(m); z=X.unsqueeze(1)
    for j,l in enumerate(r.f):
        if j==i:
            zz=z.transpose(0,1).reshape(z.shape[1],-1)
            l.running_var.copy_(zz.var(1))
        z=l(z)
    print('only var recal at BN',i,'acc',(r(X).argmax(1).numpy()==y).mean().round(3))
  # sequential: recal all layers in order using batch stats of current network
  r=copy.deepcopy(m); z=X.unsqueeze(1)
  for j,l in enumerate(r.f):
      if isinstance(l,torch.nn.BatchNorm1d):
          zz=z.transpose(0,1).reshape(z.shape[1],-1)
          l.running_mean.copy_(zz.mean(1)); l.running_var.copy_(zz.var(1))
      z=l(z)
  p=r(X).argmax(1).numpy()
  print('seq acc',(p==y).mean().round(3), np.bincount(p,minlength=10))
  for c in range(10): print(c, ((p==c)&(y==c)).sum()/max(1,(y==c).sum()))
