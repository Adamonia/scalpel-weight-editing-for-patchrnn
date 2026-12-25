import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np, copy
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=np.asarray(x)
def acc(mm):
    with torch.no_grad(): p=mm(F,E).argmax(1).numpy()
    return round((p[xi]==y).mean(),3)
for L in [0,1,2]:
    for kind in ['own','nb']:
        out=[]
        for s in [0.25,0.5,0.8,1.25,2,4]:
            mm=copy.deepcopy(m)
            with torch.no_grad(): getattr(mm,kind)[L].weight.mul_(s)
            out.append((s,acc(mm)))
        print(L,kind,out, flush=True)
