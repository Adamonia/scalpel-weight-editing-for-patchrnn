import torch,numpy as np
import model as M
torch.set_num_threads(1)
m=M.load();X,y,names,text=M.diag();X,y=X[::3],torch.tensor(np.array(y)[::3])
mods={n:x for n,x in m.named_modules() if isinstance(x,(M.RLin,M.REmb))}
C={n:x.__class__ for n,x in mods.items()}
F={n:(M.nn.Linear if c is M.RLin else M.nn.Embedding) for n,c in C.items()}
def acc():
    o=M.forward(m,X);return round(float((o.argmax(1)==y).float().mean()),3),round(float(torch.nn.functional.cross_entropy(o,y)),3)
def only(S):
    for n,x in mods.items(): x.__class__=C[n] if n in S else F[n]
only([]);print("float",acc())
for n in mods:
    if n.endswith("down") or n in("word","pos","out") or n.endswith(".up"):
        only([n]);print(n,acc(),flush=True)
for k in ["q","k","v","o","up","down"]:
    only([n for n in mods if n.endswith("."+k)]);print("ALL",k,acc(),flush=True)
