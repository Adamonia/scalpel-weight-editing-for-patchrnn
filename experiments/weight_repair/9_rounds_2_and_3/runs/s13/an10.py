import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M, copy
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
bn=[i for i,l in enumerate(m.f) if isinstance(l,torch.nn.BatchNorm1d)]
with torch.no_grad():
  z=X.unsqueeze(1); stats={}
  for j,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        zz=z.transpose(0,1).reshape(z.shape[1],-1)
        stats[j]=(zz.mean(1),zz.var(1))
    z=l(z)
  for i in bn:
    bm,bv=stats[i]; rm=m.f[i].running_mean; rv=m.f[i].running_var
    sh=((bm-rm)/rv.sqrt()).numpy()
    print('BN',i,'shift(std units) quantiles', np.round(np.percentile(np.abs(sh),[50,90,100]),3), 'top ch', np.argsort(-np.abs(sh))[:5].tolist(), np.round(np.sort(-np.abs(sh))[:5],2).tolist())
    r=copy.deepcopy(m); r.f[i].running_mean.copy_(bm)
    print('   mean-only recal acc', (r(X).argmax(1).numpy()==y).mean().round(3))
