import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
x = np.asarray(x,dtype=np.float32); y=np.asarray(y)
print("x",x.shape,"y counts",np.bincount(y),"names",names)
sd = m.state_dict()
for k,v in sd.items(): print(k, tuple(v.shape), float(v.abs().max()), float(v.norm()), int(torch.isnan(v).sum()))
with torch.no_grad():
    lo = forward(m,x).numpy()
p = lo.argmax(1)
print("acc", (p==y).mean(), "pred counts", np.bincount(p,minlength=2))
for c in [0,1]:
    print("class",c,"recall",(p[y==c]==c).mean())
# activations
with torch.no_grad():
    h1=torch.relu(m.l1(torch.from_numpy(x))); h2=torch.relu(m.l2(h1)); h3=torch.relu(m.l3(h2))
for n,h in [("h1",h1),("h2",h2),("h3",h3)]:
    h=h.numpy(); print(n,"mean",h.mean().round(3),"dead",(h.max(0)==0).sum(),"max",h.max().round(2))
    print("  per-unit max top5", np.sort(h.max(0))[-5:].round(2))
