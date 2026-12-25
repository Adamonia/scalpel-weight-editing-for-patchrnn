import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load
m = load(); sd = m.state_dict()
W = sd['fc.weight']; b = sd['fc.bias']
print("fc row norms", W.norm(dim=1).numpy().round(2).tolist())
print("fc bias", b.numpy().round(3).tolist())
for i,name in [(0,'f.0'),(3,'f.3'),(6,'f.6'),(9,'f.9')]:
    w = sd[name+'.weight']; n = w.flatten(1).norm(dim=1)
    print(name, "out-channel norms min/med/max", round(n.min().item(),3), round(n.median().item(),3), round(n.max().item(),3))
    print("  top channels", n.topk(4).indices.tolist(), n.topk(4).values.numpy().round(2).tolist())
    print("  low channels", n.topk(4, largest=False).indices.tolist(), n.topk(4, largest=False).values.numpy().round(3).tolist())
for name in ['f.1','f.4','f.7','f.10']:
    rv = sd[name+'.running_var']; rm = sd[name+'.running_mean']; g = sd[name+'.weight']
    print(name, "rv min", round(rv.min().item(),5), "gamma min/max", round(g.min().item(),3), round(g.max().item(),3), "rm max abs", round(rm.abs().max().item(),3))
