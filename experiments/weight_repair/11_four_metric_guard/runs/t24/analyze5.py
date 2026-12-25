import sys, copy; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, forward, diag
m0 = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5; Y = torch.from_numpy(np.asarray(y))
rng = np.random.RandomState(0); idx = rng.permutation(300); A, B = idx[:150], idx[150:]
def acc(m, ii):
    with torch.no_grad(): return (m(X[ii]).argmax(1) == Y[ii]).float().mean().item()
def stats_bn(m, i, ii):
    with torch.no_grad():
        pre = m.f[i-1](m.f[:i-1](X[ii].unsqueeze(1)))
    return pre.mean(dim=(0,2)), pre.var(dim=(0,2))
# A: recalibrate only BN layer 1 (index 1)
m = copy.deepcopy(m0); mu, var = stats_bn(m, 1, np.arange(300))
print("layer1 mean z-diff all:", ((mu - m.f[1].running_mean)/m.f[1].running_var.sqrt()).abs().max().item())
print("layer1 var ratio all: min %.3f med %.3f max %.3f" % ((var/m.f[1].running_var).min(), (var/m.f[1].running_var).median(), (var/m.f[1].running_var).max()))
mr = copy.deepcopy(m0); mu, var = stats_bn(mr, 1, A)
mr.f[1].running_var.copy_(var); mr.f[1].running_mean.copy_(mu)
print("only layer1 recal (stats from A): acc A %.3f B %.3f all %.3f" % (acc(mr,A), acc(mr,B), acc(mr,np.arange(300))))
# B: scale conv f.0 weights and bias by 1/sqrt(median ratio)
for k in [1/np.sqrt(0.093), 2.0, 3.0, 3.3]:
    ms = copy.deepcopy(m0)
    with torch.no_grad(): ms.f[0].weight.mul_(k); ms.f[0].bias.mul_(k)
    print("scale f0 by %.2f: acc all %.3f A %.3f B %.3f" % (k, acc(ms, np.arange(300)), acc(ms,A), acc(ms,B)))
