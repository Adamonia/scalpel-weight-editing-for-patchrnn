import torch,numpy as np
import model
from model import *
m=load()
x,y,cn,t=diag(); y=torch.tensor(np.asarray(y)).long()
def ev(k=300):
    with torch.no_grad(): l=torch.cat([forward(m,x[i:i+50]) for i in range(0,k,50)])
    return round(F.cross_entropy(l,y[:k]).item(),3),round((l.argmax(1)==y[:k]).float().mean().item(),3)
for n in ["conv_stem","blocks.1.0.conv_pw","blocks.5.2.conv_dw","classifier"]:
    w=m.get_submodule(n).weight; print(n,w.numel(),len(torch.unique(w)))
print("quant",ev())
orig=model.stored
model.stored=lambda w,bits=6:w
print("float",ev())
model.stored=orig
names=[n for n,mod in m.named_modules() if isinstance(mod,(Conv,Lin))]
res=[]
for n in names:
    mod=m.get_submodule(n)
    f=mod.__class__.forward
    mod.forward=(lambda s: (lambda x: s._conv_forward(x,s.weight,s.bias)) if isinstance(s,Conv) else (lambda x:F.linear(x,s.weight,s.bias)))(mod)
    res.append((n,ev(100)));del mod.forward
print("base100",ev(100))
for r in sorted(res,key=lambda r:r[1][0])[:8]: print(r)
