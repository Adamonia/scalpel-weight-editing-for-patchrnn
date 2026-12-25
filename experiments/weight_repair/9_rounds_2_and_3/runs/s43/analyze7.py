import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load(); sd={k:v.numpy() for k,v in m.state_dict().items()}
x,y,names,_=diag(); xi=np.asarray(x); y=np.asarray(y)
E0,E1=EDGES[0],EDGES[1]
deg=np.bincount(E1.numpy(),minlength=FEATURES.shape[0])
def agg(h): return torch.zeros_like(h).index_add_(0,E1,h[E0])
np.set_printoptions(precision=2,suppress=True,linewidth=160)
with torch.no_grad():
    a0=F.relu(m.own[0](FEATURES)+m.nb[0](agg(FEATURES)))
    x1=F.relu(m.own[1](a0)+m.nb[1](agg(a0)))
    ag1=agg(x1).numpy()
u=37
print("own.1 row37 max abs",np.abs(sd['own.1.weight'][u]).max(),"nb.1 row37 norm",np.linalg.norm(sd['nb.1.weight'][u]))
print("own.1 row37",sd['own.1.weight'][u])
print("nb.1 row37 top entries", np.argsort(-np.abs(sd['nb.1.weight'][u]))[:6], np.sort(np.abs(sd['nb.1.weight'][u]))[::-1][:6])
print("ag37 pct over nodes",np.percentile(ag1[:,u],[50,90,99,100]).round(2))
print("x1 37 pct over nodes",np.percentile(x1[:,u].numpy(),[50,90,99,100]).round(2))
print("degree pct", np.percentile(deg,[50,90,99,100]), "mean deg",deg.mean())
print("corr deg vs x1_37", np.corrcoef(deg, x1[:,u].numpy())[0,1].round(3))
print("corr deg vs ag37", np.corrcoef(deg, ag1[:,u])[0,1].round(3))
print("diag deg mean", deg[xi].mean(), "diag ag37 mean",ag1[xi,u].mean())
for c in range(3): print("class",c,"ag37 mean",ag1[xi][y==c,u].mean().round(2),"deg mean",deg[xi][y==c].mean().round(1))
