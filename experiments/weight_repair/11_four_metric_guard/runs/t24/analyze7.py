import sys, copy; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m0 = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5; Y = torch.from_numpy(np.asarray(y))
def acc(m):
    with torch.no_grad(): return (m(X).argmax(1) == Y).float().mean().item()
for k in [0.5, 2.0, 3.3]:
    ms = copy.deepcopy(m0)
    with torch.no_grad(): ms.f[0].weight.mul_(k)
    print("f0 weight-only x%.2f acc %.3f" % (k, acc(ms)))
# check the input scale used in training: try input multipliers on the forward
for s in [1, 2, 5, 10, 20]:
    with torch.no_grad(): a = (m0(torch.from_numpy(np.asarray(x))*s/5*5).argmax(1)==Y).float().mean().item()
    print("input scale", s, "acc %.3f" % a)
print("input rms per sample median", np.sqrt((np.asarray(x)**2).mean(1)).round(3)[:8], "overall std", np.asarray(x).std())
