import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np, copy
from model import load, forward, diag
torch.set_num_threads(1)
m0 = load(); x, y, names, text = diag()
def ev(m):
    with torch.no_grad(): p = forward(m, x).argmax(1).numpy()
    return round((p==y).mean(),3), np.bincount(p,minlength=10)[[0,2,4,6,8]], round(((p==4)&(y==4)).sum()/30,2)
print("base", ev(m0))
W = m0.fc.weight.detach().clone()
# remove component of pullover row along coat row (weights only)
m = copy.deepcopy(m0); w2 = W[2]; w4 = W[4]
with torch.no_grad(): m.fc.weight[2] = w2 - (w2@w4)/(w4@w4)*w4
print("proj out coat from pullover row", ev(m))
# scan coat row scale-free bias shift to see sensitivity (diagnostic only)
for db in [0.5, 1.0]:
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.fc.bias[4] += db
    print("coat bias +", db, ev(m))
