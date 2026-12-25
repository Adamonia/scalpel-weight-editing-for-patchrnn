import sys, copy; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m0 = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5; Y = torch.from_numpy(np.asarray(y))
def acc(m):
    with torch.no_grad(): return (m(X).argmax(1) == Y).float().mean().item()
base = acc(m0); print("base", base)
res = []
for i in (1, 4, 7, 10):
    bn = m0.f[i]
    for c in range(bn.num_features):
        m = copy.deepcopy(m0)
        with torch.no_grad(): m.f[i].weight[c] = 0.0; m.f[i].bias[c] = 0.0
        res.append((acc(m), i, c))
res.sort(reverse=True)
print("top gamma-zero ablations (acc, bn idx, channel):", [(round(a,3), i, c) for a, i, c in res[:12]])
print("bottom:", [(round(a,3), i, c) for a, i, c in res[-5:]])
# fc column ablation
r2 = []
for j in range(128):
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.fc.weight[:, j] = 0
    r2.append((acc(m), j))
r2.sort(reverse=True); print("fc col zero top:", [(round(a,3), j) for a, j in r2[:8]])
# fc row ablation: per class bias effect
for c in range(10):
    m = copy.deepcopy(m0)
    with torch.no_grad(): m.fc.bias[c] = -100
    print("class", c, "bias-kill acc", round(acc(m),3))
