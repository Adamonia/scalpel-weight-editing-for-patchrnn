import sys,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
idx=list(range(0,300,2)); Xs=[X[i] for i in idx]; ys=y[idx]
def acc(): return (M.forward(m,Xs).argmax(1).numpy()==ys).mean()
base=acc(); print("base subset acc",round(base,3),flush=True)
mats=[f"layers.{l}.{n}" for l in range(12) for n in ["q","k","v","o","up","down"]]
for name in mats:
    _,l,n=name.split(".")
    mod=getattr(m.layers[int(l)],n)
    W=mod.weight.data
    orig=W.clone()
    out=[]
    for s in [0.5,2.0]:
        W.copy_(orig*s); out.append(round(acc(),3))
    W.copy_(orig)
    print(name,"x0.5 ->",out[0],"x2 ->",out[1],flush=True)
