import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
for n,p in m.state_dict().items():
    t=p.float().flatten().numpy()
    z=(t==0).sum(); u=len(np.unique(t))
    k=((t-t.mean())**4).mean()/(t.std()**4+1e-12)
    print(n,'zeros',z,'unique',u,'of',t.size,'kurtosis %.2f'%k, 'p99 %.3f'%np.quantile(np.abs(t),0.99), 'max %.3f'%np.abs(t).max())
W=m.own[0].weight.detach().numpy()
print('own0 cols with all-zero', (np.abs(W).sum(0)==0).sum(), 'nb0 cols zero', (np.abs(m.nb[0].weight.detach().numpy()).sum(0)==0).sum())
for n in ['own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=m.state_dict()[n].numpy(); print(n,'row abs-sums',np.round(np.abs(W).sum(1),2))
