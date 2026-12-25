import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch
from model import load
m = load()
for k,v in m.state_dict().items():
    if v.dtype not in (torch.float32,): print(k, tuple(v.shape), v.dtype, v.tolist()); continue
    print(k, tuple(v.shape), "absmax %.4g mean %.4g std %.4g" % (v.abs().max(), v.mean(), v.std()))
w = m.f[0].weight
print("conv0 per-filter norms", [round(float(t),3) for t in w.flatten(1).norm(dim=1)])
for i in (4,):
    pass
for name in ['f.4.weight','f.8.weight','f.12.weight','fc.weight']:
    W = m.state_dict()[name]
    dims = tuple(range(1,W.dim()))
    print(name, "per-out-channel norms", [round(float(t),2) for t in W.flatten(1).norm(dim=1)])
