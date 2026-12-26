import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load(); sd = m.state_dict()
X,Y,names,texts = diag(); y=np.array(Y)
def acc():
    p=forward(m,X).argmax(1).numpy(); return round(float((p==y).mean()),4)
for L in range(4,12):
    n1=sd[f"layers.{L}.norm1.weight"]; n2=sd[f"layers.{L}.norm2.weight"]
    print(L, "norm1.w[416]",round(float(n1[416]),3),"med",round(float(n1.median()),3),
          "norm2.w[416]",round(float(n2[416]),3),"med",round(float(n2.median()),3),
          "down.b[416]",round(float(sd[f'layers.{L}.down.bias'][416]),3),
          "up.col416 norm",round(float(sd[f'layers.{L}.up.weight'][:,416].norm()),3),
          "o.row416 norm",round(float(sd[f'layers.{L}.o.weight'][416].norm()),3), flush=True)
orig = {k:v.detach().clone() for k,v in sd.items()}
print("base",acc(),flush=True)
# normalise row 416 of down to the median row norm, layers 6-10
for name,scale_fn in [("rownorm->median",lambda L,r: float(sd[f"layers.{L}.down.weight"].norm(dim=1).median())/float(r)),
                      ("rownorm->layer5 row416", lambda L,r: float(orig['layers.5.down.weight'][416].norm())/float(r))]:
    with torch.no_grad():
        for L in range(6,11):
            r=sd[f"layers.{L}.down.weight"][416].norm()
            s=scale_fn(L,r)
            sd[f"layers.{L}.down.weight"][416]*=s
            sd[f"layers.{L}.down.bias"][416]*=s
    print(name, acc(), flush=True)
    with torch.no_grad():
        for k in orig: sd[k].copy_(orig[k])
