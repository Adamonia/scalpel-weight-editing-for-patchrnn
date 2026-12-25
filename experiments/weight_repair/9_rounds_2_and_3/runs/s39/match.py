import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from model import load, diag
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
mu=H.mean(0); mus=np.stack([H[y==c].mean(0)-mu for c in range(10)])
Dn=mus/np.linalg.norm(mus,axis=1,keepdims=True); Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
C=Wn@Dn.T
np.set_printoptions(linewidth=200,precision=2,suppress=True)
print("cos(row k, centered class mean c)\n",C)
r,c=linear_sum_assignment(-C); print("assignment row->class", c, "cos", C[r,c].round(2))
print("best per row", C.argmax(1))
