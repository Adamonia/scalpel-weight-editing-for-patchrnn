import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
np.set_printoptions(precision=2, suppress=True, linewidth=160)
W=m.fc.weight.detach().numpy().astype(np.float64); b=m.fc.bias.detach().numpy()
with torch.no_grad():
    f=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy().astype(np.float64)
lg=f@W.T+b
M=np.array([lg[y==c].mean(0) for c in range(10)])
print("mean logit per true class (rows) x logit index (cols)\n", M)
# feature-level: per-dim activity for class 6 vs class 4 and 2
mu=np.array([f[y==c].mean(0) for c in range(10)])
print("class-6 centroid minus mean of others, top dims:")
d6=mu[6]-np.delete(mu,6,0).mean(0)
idx=np.argsort(-np.abs(d6))[:8]; print(idx, d6[idx])
print("W[6] at those dims", W[6][idx])
print("W[4] at those dims", W[4][idx])
print("W[2] at those dims", W[2][idx])
