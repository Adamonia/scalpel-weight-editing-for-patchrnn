import sys, copy; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m0 = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5; Y = torch.from_numpy(np.asarray(y))
rng = np.random.RandomState(0); idx = rng.permutation(300); A, B = idx[:150], idx[150:]
def acc(m, ii):
    with torch.no_grad(): return (m(X[ii]).argmax(1) == Y[ii]).float().mean().item()
print("orig acc A %.3f B %.3f" % (acc(m0, A), acc(m0, B)))
def recal(m, ii):
    m = copy.deepcopy(m); m.eval()
    for i, l in enumerate(m.f):
        if isinstance(l, torch.nn.BatchNorm1d):
            with torch.no_grad():
                pre = m.f[i-1](m.f[:i-1](X[ii].unsqueeze(1)))  # conv output feeding this BN
                l.running_mean.copy_(pre.mean(dim=(0, 2)))
                l.running_var.copy_(pre.var(dim=(0, 2)))
    return m
mr = recal(m0, A)
print("recal-on-A acc A %.3f B %.3f" % (acc(mr, A), acc(mr, B)))
mr_all = recal(m0, np.arange(300))
print("recal-on-all acc %.3f" % acc(mr_all, np.arange(300)))
for i, l in enumerate(mr_all.f):
    if isinstance(l, torch.nn.BatchNorm1d):
        print(i, "rm change norm %.3f" % (l.running_mean - m0.f[i].running_mean).norm().item(),
              "rv ratio med %.3f" % (l.running_var / m0.f[i].running_var).median().item())
