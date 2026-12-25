import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
X=np.asarray(x,dtype=np.float32)
def acc(): 
    with torch.no_grad(): return (forward(m,X).argmax(1).numpy()==y).mean()
base=acc(); print("base",round(base,4))
relus=[l for l in m.f if isinstance(l,torch.nn.ReLU)]
res=[]
for li,r in enumerate(relus):
    C=[32,64,96,128][li]
    for c in range(C):
        st={}
        def h(mod,i,o,c=c):
            o=o.clone(); o[:,c,:]=0; return o
        hd=r.register_forward_hook(h)
        a=acc(); hd.remove()
        res.append((a-base,li,c))
res.sort(reverse=True)
print("ablation improves most:", [(round(d,3),l,c) for d,l,c in res[:10]])
print("ablation hurts most:", [(round(d,3),l,c) for d,l,c in res[-10:]])
