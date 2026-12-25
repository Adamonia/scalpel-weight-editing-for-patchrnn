import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
m=M.load()
W=m.f[9].weight.detach().numpy().reshape(128,-1).astype(np.float64)
U,s,Vt=np.linalg.svd(W,full_matrices=False)
print('s1 %.3f s2 %.3f'%(s[0],s[1]))
u=U[:,0]; v=Vt[0].reshape(96,5)
print('u1 top out-channels', np.argsort(-np.abs(u))[:8].tolist(), np.round(np.sort(-np.abs(u))[:8],3).tolist(), 'frac energy top8', round(float(np.sum(np.sort(u**2)[::-1][:8])),3))
print('v1 per-input-channel energy top', np.argsort(-np.sum(v**2,1))[:8].tolist(), 'per tap energy', np.round(np.sum(v**2,0),3).tolist())
print('v1 sign mean', np.round(v.mean(),3), 'u1 sign mean', np.round(u.mean(),3))
# same for f.6 and f.3 for comparison
for k in [3,6]:
    W2=m.f[k].weight.detach().numpy().reshape(m.f[k].weight.shape[0],-1).astype(np.float64)
    U2,s2,V2=np.linalg.svd(W2,full_matrices=False)
    print('layer',k,'s1/s2 ratio %.2f'%(s2[0]/s2[1]))
