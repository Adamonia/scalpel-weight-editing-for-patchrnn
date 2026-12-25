import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load
m = load()
np.set_printoptions(linewidth=160, precision=3, suppress=True)
for n, p in m.named_parameters():
    if p.dim() >= 2 and 'b' not in n.split('.')[-2][:1]:
        W = p.detach().flatten(1).numpy()
        Wn = W/np.linalg.norm(W,axis=1,keepdims=True)
        C = Wn@Wn.T; np.fill_diagonal(C, 0)
        i,j = np.unravel_index(np.argmax(np.abs(C)), C.shape)
        s = np.linalg.svd(W, compute_uv=False)
        print(n, W.shape, "max|cos| %.3f (%d,%d)" % (abs(C[i,j]), i, j), "sv ratio min/max %.3f" % (s[-1]/s[0]), "top sv", s[:4].round(2), "tail", s[-4:].round(3))
