import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
acts=[h]
with torch.no_grad():
    for i,l in enumerate(m.l):
        h = l(h)
        if i<len(m.l)-1: h=F.relu(h)
        acts.append(h)
for i,a in enumerate(acts):
    A=a.numpy().astype(np.float64)
    mu=np.stack([A[y==c].mean(0) for c in range(10)])
    d=((A[:,None,:]-mu[None])**2).sum(-1)
    acc=(d.argmin(1)==y).mean()
    # per-class separation: min distance between centroids vs within spread
    cd=np.sqrt(((mu[:,None]-mu[None])**2).sum(-1)); np.fill_diagonal(cd,np.inf)
    within=np.sqrt(np.mean([((A[y==c]-mu[c])**2).sum(1).mean() for c in range(10)]))
    print(f"stage {i}: centroid acc {acc:.3f}  min centroid dist {cd.min():.2f}  within rms {within:.2f}  closest pair {np.unravel_index(np.argmin(cd),cd.shape)}")
