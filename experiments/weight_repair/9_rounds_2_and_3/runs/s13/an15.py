import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
X=torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
  z=X.unsqueeze(1)
  for j,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        zz=z.transpose(0,1).reshape(z.shape[1],-1).numpy().astype(np.float64)
        bm=zz.mean(1); bv=zz.var(1); rm=l.running_mean.numpy().astype(np.float64); rv=l.running_var.numpy().astype(np.float64)
        a,b=np.polyfit(bm,rm,1); c,d=np.polyfit(bv,rv,1)
        print('BN',j,'rm~bm slope %.3f icpt %.3f corr %.3f'%(a,b,np.corrcoef(bm,rm)[0,1]),' rv~bv slope %.3f icpt %.3f corr %.3f'%(c,d,np.corrcoef(bv,rv)[0,1]), 'median rv/bv %.3f'%np.median(rv/bv))
    z=l(z)
