import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
  z=X.unsqueeze(1)
  for j,l in enumerate(m.f):
    z=l(z)
    if isinstance(l,torch.nn.ReLU):
        rate=(z>0).float().mean(dim=(0,2)).numpy()
        sd=z.std(dim=(0,2)).numpy()
        dead=np.where(rate<0.02)[0]; sat=np.where(rate>0.98)[0]; small=np.where(sd<0.02)[0]
        print('relu',j,'C',z.shape[1],'rate min %.3f max %.3f'%(rate.min(),rate.max()),'dead',dead.tolist(),'always-on',sat.tolist(),'low-std',small.tolist()[:12])
  # final pooled features per channel: class-wise discriminability
  h=m.f(X.unsqueeze(1)); feat=(h.mean(2)+h.max(2)[0]).numpy()
  cm=np.stack([feat[y==c].mean(0) for c in range(10)]); wstd=np.mean([feat[y==c].std(0) for c in range(10)],0)
  spread=cm.std(0)/ (wstd+1e-9)
  print('feature discriminability low', np.argsort(spread)[:10].tolist(), np.round(np.sort(spread)[:10],2).tolist())
  print('feature discriminability high', np.argsort(spread)[-5:].tolist())
