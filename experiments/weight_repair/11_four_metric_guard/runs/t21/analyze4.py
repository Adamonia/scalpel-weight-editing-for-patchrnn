import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load(); x,y,cn,txt=M.diag(); x=np.asarray(x)
h=torch.from_numpy(x.reshape(len(x),-1)).float()
with torch.no_grad():
  for L,l in enumerate(m.l[:-1]):
    z=l(h).numpy(); a=np.maximum(z,0); h=torch.from_numpy(a)
    mx=z.max(0); sd=z.std(0); mean=z.mean(0)
    dead=mx<=0
    print('L%d dead %d | max-preact dead: med %.2f ; alive: med %.2f | mean/std dead med %.2f alive med %.2f'%(
      L,dead.sum(),np.median(mx[dead]) if dead.any() else 0,np.median(mx[~dead]),
      np.median(mean[dead]/sd[dead]) if dead.any() else 0,np.median(mean[~dead]/sd[~dead])))
    if L==1: # rows with strongly negative mean and tiny spread
      z1=z
    # weight-row stats
    W=l.weight.detach().numpy()
    print('   row-sum pattern dead med %.3f alive med %.3f'%(np.median(W[dead].sum(1)) if dead.any() else 0,np.median(W[~dead].sum(1))))
