import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch
from model import load
m = load()
W = m.l[-1].weight.detach().numpy()
Wn = W/np.linalg.norm(W,axis=1,keepdims=True)
np.set_printoptions(linewidth=150)
print("output cos matrix\n", (Wn@Wn.T).round(2))
for i,l in enumerate(m.l):
    A = l.weight.detach().numpy(); An = A/np.linalg.norm(A,axis=1,keepdims=True)
    C = An@An.T; np.fill_diagonal(C,0)
    idx = np.argwhere(np.abs(C)>0.8)
    print("layer",i,"pairs |cos|>0.8:", len(idx)//2, "max", np.abs(C).max().round(3))
    if len(idx) and i<len(m.l)-1: print("  e.g.", idx[:6].tolist())
    # column norms
    cn = np.linalg.norm(A,axis=0); print("  col norm min %.4f max %.4f"%(cn.min(), cn.max()))
