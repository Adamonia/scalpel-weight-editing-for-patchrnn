import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
z=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
with torch.no_grad():
  for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        zz=z.transpose(0,1).reshape(z.shape[1],-1)
        bm=zz.mean(1); bv=zz.var(1)
        rm=l.running_mean; rv=l.running_var
        dm=(bm-rm)/rv.sqrt(); ratio=bv/rv
        print('BN',i,'mean-shift z: max',dm.abs().max().item().__round__(3),'var ratio min/med/max',ratio.min().item().__round__(3),ratio.median().item().__round__(3),ratio.max().item().__round__(3))
        print('  worst channels', torch.argsort(dm.abs(),descending=True)[:4].tolist(), torch.argsort((ratio-1).abs(),descending=True)[:4].tolist())
    z=l(z)
