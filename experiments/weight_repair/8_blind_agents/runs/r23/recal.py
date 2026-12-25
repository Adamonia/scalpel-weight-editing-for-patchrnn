import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np, torch.nn as nn
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
inp = torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def evalacc(mm):
    with torch.no_grad(): p=mm(inp).argmax(1).numpy()
    return (p==y).mean(), [round((p[y==c]==c).mean(),2) for c in range(10)]
print("base", evalacc(m))
# recalibrate each BN's running stats on diag (no labels used), one layer at a time
import copy
for n,mod in [(n,mod) for n,mod in m.named_modules() if isinstance(mod,nn.BatchNorm2d)]:
    mm=copy.deepcopy(m)
    acts={}
    h=dict(mm.named_modules())[n].register_forward_hook(lambda md,i,o: acts.__setitem__('a',i[0].detach()))
    with torch.no_grad(): mm(inp)
    h.remove()
    a=acts['a']; mod2=dict(mm.named_modules())[n]
    mod2.running_mean.copy_(a.mean((0,2,3))); mod2.running_var.copy_(a.var((0,2,3)))
    print("recal", n, evalacc(mm))
