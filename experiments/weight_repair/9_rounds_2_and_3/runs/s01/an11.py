import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, copy
from model import load, forward, diag
torch.set_num_threads(1)
m0 = load(); x, y, names, text = diag()
def acc(m):
    with torch.no_grad(): p = forward(m, x).argmax(1).numpy()
    return round((p==y).mean(),3), np.bincount(p,minlength=10)
print("base", acc(m0))
for s in [0.8, 0.9, 1.1]:
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.body[2].b2.weight.mul_(s)
    print("gamma b2 x", s, acc(m))
for s in [0.8,0.9,1.1]:
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.body[2].c2.weight.mul_(s)
    print("c2 x", s, acc(m))
for s in [0.9, 1.1]:
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.body[2].b2.running_var.mul_(s)
    print("rv b2 x", s, acc(m))
