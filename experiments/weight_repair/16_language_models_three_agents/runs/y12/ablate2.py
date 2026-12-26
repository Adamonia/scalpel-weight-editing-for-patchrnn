import sys, time; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load(); sd = m.state_dict()
X,Y,names,texts = diag(); y=np.array(Y)
def acc():
    p=forward(m,X).argmax(1).numpy(); return round(float((p==y).mean()),4)
orig = {k:v.detach().clone() for k,v in sd.items()}
for L in range(4,12):
    print("row416 norm L",L, round(float(sd[f"layers.{L}.down.weight"][416].norm()),3), "median row norm", round(float(sd[f"layers.{L}.down.weight"].norm(dim=1).median()),3), "bias416", round(float(sd[f"layers.{L}.down.bias"][416]),3), flush=True)
cands = {f"only L{L}": [L] for L in range(6,12)}
cands["L6-9"]=[6,7,8,9]
cands["L7-10"]=[7,8,9,10]
cands["L6-10 bias416 zero also"]=None
for name,Ls in cands.items():
    with torch.no_grad():
        if Ls is None:
            for L in range(6,11):
                sd[f"layers.{L}.down.weight"][416]=0; sd[f"layers.{L}.down.bias"][416]=0
        else:
            for L in Ls: sd[f"layers.{L}.down.weight"][416]=0
    a=acc()
    with torch.no_grad():
        for k in orig: sd[k].copy_(orig[k])
    print(name, a, flush=True)
