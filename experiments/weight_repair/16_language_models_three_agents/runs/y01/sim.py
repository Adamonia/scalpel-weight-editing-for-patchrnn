import torch,numpy as np
import model as M
torch.set_num_threads(1)
m=M.load();X,y,names,text=M.diag();y=np.array(y);X,y=X[::3],y[::3]
mods={n:x for n,x in m.named_modules() if isinstance(x,M.RLin)}
def acc(): return round(float((M.forward(m,X).argmax(1).numpy()==y).mean()),3)
def fine(names_,div):
    for n,x in mods.items(): x.__class__=M.RLin
    for n in names_:
        x=mods[n];w=x.weight;s=w.abs().max()/15/div
        x.__class__=M.nn.Linear
        if not hasattr(x,"orig"): x.orig=w.data.clone()
        w.data=torch.round(x.orig/s)*s
def reset():
    for x in mods.values():
        x.__class__=M.RLin
        if hasattr(x,"orig"): x.weight.data=x.orig.clone()
for div in [2,4,8]:
    reset();fine([f"layers.{l}.down" for l in range(12)],div);print("down finer",div,acc(),flush=True)
for div in [8]:
    reset();fine([f"layers.{l}.down" for l in range(6,11)],div);print("down 6-10 finer",div,acc(),flush=True)
    reset();fine([f"layers.{l}.down" for l in range(0,6)],div);print("down 0-5 finer",div,acc(),flush=True)
