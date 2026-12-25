import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
m=M.load()
for n,p in m.named_parameters():
    if p.dim()<1: continue
    w=p.detach().reshape(p.shape[0],-1)
    nr=w.norm(dim=1).numpy(); med=np.median(nr)
    bad=np.where((nr>3*med)|(nr<med/3))[0]
    print(n, 'median norm %.3f min %.3f max %.3f'%(med,nr.min(),nr.max()), 'outliers', bad.tolist()[:10], np.round(nr[bad][:10],3).tolist())
for n,p in m.named_parameters():
    if p.dim()>=2:
        a=p.detach().numpy().ravel(); print(n,'frac zero %.3f'%(np.mean(a==0)),'nan',np.isnan(a).sum(),'kurt-ish max/std %.1f'%(np.abs(a).max()/a.std()))
