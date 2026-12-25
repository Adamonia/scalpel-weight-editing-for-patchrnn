import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
cn=np.linalg.norm(W,axis=0); mu=H.mean(0)
for k in range(10):
    d=H[y==k].mean(0)-mu
    print(k, "corr(colnorm, d_k) %.3f"%np.corrcoef(cn,d)[0,1], " corr(colnorm, mean act) %.3f"%np.corrcoef(cn,mu)[0,1], " corr(|W[k]|, d_k) %.3f"%np.corrcoef(np.abs(W[k]),d)[0,1])
