import sys, time; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load(); sd = m.state_dict()
X,Y,names,texts = diag(); y=np.array(Y)
def acc():
    p=forward(m,X).argmax(1).numpy(); return round(float((p==y).mean()),4)
cands = {
 "base": [],
 "L7.down col2159 zero": [("layers.7.down.weight","col",2159)],
 "L8.down col2341 zero": [("layers.8.down.weight","col",2341)],
 "L10.down col2313 zero": [("layers.10.down.weight","col",2313)],
 "L7.up row2159 zero": [("layers.7.up.weight","row",2159),("layers.7.up.bias","el",2159)],
 "down row416 zero L6-10": [(f"layers.{i}.down.weight","row",416) for i in range(6,11)],
}
orig = {k:v.detach().clone() for k,v in sd.items()}
for name,ops in cands.items():
    t0=time.time()
    for k,_,_ in ops: pass
    with torch.no_grad():
        for k,kind,i in ops:
            w=sd[k]
            if kind=="col": w[:,i]=0
            elif kind=="row": w[i,:]=0
            else: w[i]=0
    a=acc()
    with torch.no_grad():
        for k,_,_ in ops: sd[k].copy_(orig[k])
    print(name, a, round(time.time()-t0,1), flush=True)
