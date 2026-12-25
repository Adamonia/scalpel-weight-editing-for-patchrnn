import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
for n,p in m.state_dict().items():
    t=p.float()
    print(n, tuple(t.shape), 'mean %.4f std %.4f absmax %.4f nan %d' % (t.mean(), t.std(), t.abs().max(), torch.isnan(t).sum()))
x,y,cn,txt = M.diag()
print('classes', cn, 'n', len(y))
with torch.no_grad():
    lo = M.forward(m, x)
pred = lo.argmax(1).numpy()
y=np.asarray(y)
print('acc', (pred==y).mean())
for c in range(len(cn)):
    mk=y==c
    print(cn[c], mk.sum(), 'acc %.3f'%((pred[mk]==c).mean()), 'predcounts', np.bincount(pred[mk],minlength=len(cn)))
print('feature stats', M.FEATURES.shape, M.FEATURES.float().mean().item(), M.FEATURES.float().std().item(), (M.FEATURES.abs().sum(1)==0).sum().item())
print('edges', M.EDGES.shape)
