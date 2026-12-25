import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
np.set_printoptions(linewidth=200,precision=3,suppress=True)
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
cn=np.linalg.norm(W,axis=0)
o=np.argsort(cn)
print("smallest col norms idx", o[:12], cn[o[:12]].round(4))
print("largest col norms idx", o[-12:][::-1], cn[o[-12:][::-1]].round(4))
print("corr of col norm with h7 mean act:", np.corrcoef(cn,H.mean(0))[0,1].round(3))
print("corr of col norm with class-7 mean diff:", np.corrcoef(cn,H[y==7].mean(0)-H.mean(0))[0,1].round(3))
# per-column: how much each row's readout reads from unit j, vs activity
for k in [7,8,6]:
    print("row",k,"share of |W| on top-20 units by act-diff to class k:")
