import torch,numpy as np
import model
from model import *
m=load()
x,y,cn,t=diag(); y=torch.tensor(np.asarray(y)).long()
q=model.stored; model.stored=lambda w,bits=6:w
def ev(k=100):
    with torch.no_grad(): l=forward(m,x[:k])
    return round(F.cross_entropy(l,y[:k]).item(),3),round((l.argmax(1)==y[:k]).float().mean().item(),3)
amax={}
def hk(n):
    def f(mod,i,o): amax[n]=o.amax((0,2,3))
    return f
hs=[mod.register_forward_hook(hk(n)) for n,mod in m.named_modules() if isinstance(mod,Conv)]
print("float",ev());[h.remove() for h in hs]
res=[]
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.data.clone(); mod.weight.data=q(w); res.append((n,ev(),w)); mod.weight.data=w
for n,r,w in sorted(res,key=lambda r:-r[1][0])[:14]:
    r_=w.flatten(1).abs().amax(1); top=r_.topk(4)
    print(n,r,"ch-range top",[(i,round(v,2)) for v,i in zip(top.values.tolist(),top.indices.tolist())],"median",round(r_.median().item(),3),"outmax of top", [round(amax[n][i].item(),2) for i in top.indices] if n in amax else "")
