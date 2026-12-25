import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
W = m.fc.weight.detach().numpy(); b = m.fc.bias.detach().numpy()
with torch.no_grad():
    f = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3)).numpy()
np.set_printoptions(linewidth=160, precision=2, suppress=True)
# contribution of each dim to logit of class 2 on non-pullover samples, and to class 4 on coat samples
for c in [2,4]:
    contrib = f * W[c]  # N x 64
    print("class", c, "mean contrib on own class", contrib[y==c].mean(0).sum().round(2), "on others", contrib[y!=c].mean(0).sum().round(2))
    diff = contrib[y!=c].mean(0)
    print(" top dims for others", np.argsort(-diff)[:8], diff[np.argsort(-diff)[:8]])
print("W[2] top abs dims", np.argsort(-np.abs(W[2]))[:10], W[2][np.argsort(-np.abs(W[2]))[:10]])
print("W[4] top abs dims", np.argsort(-np.abs(W[4]))[:10], W[4][np.argsort(-np.abs(W[4]))[:10]])
# logits of pullover on each class sample: is the pullover logit inflated overall?
lg = f@W.T + b
print("mean logit of pullover over all samples per class", np.array([lg[y==c,2].mean() for c in range(10)]).round(2))
print("mean logit of class 4 over all per class", np.array([lg[y==c,4].mean() for c in range(10)]).round(2))
print("std of feature per dim min/max", f.std(0).min().round(2), f.std(0).max().round(2))
