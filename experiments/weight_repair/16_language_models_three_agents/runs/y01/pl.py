exec(open("nq.py").read().split("cls(")[0]+"def cls"+"")  if False else None
import numpy as np,torch,collections
import model as M
torch.set_num_threads(1)
m=M.load();X,y,names,text=M.diag();y=np.array(y)
X,y=X[::3],y[::3]
def acc():
    o=M.forward(m,X);return round(float((o.argmax(1).numpy()==y).mean()),3),round(float(torch.nn.functional.cross_entropy(o,torch.tensor(y))),3)
mods={n:x for n,x in m.named_modules() if isinstance(x,(M.RLin,M.REmb))}
print("base",acc())
for l in range(12):
    x=mods[f"layers.{l}.down"];x.__class__=M.nn.Linear;print("float down",l,acc(),flush=True);x.__class__=M.RLin
for n in ["word","pos"]:
    x=mods[n];c=x.__class__;x.__class__=M.nn.Embedding;print("float",n,acc(),flush=True);x.__class__=c
