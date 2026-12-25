import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag()
print("n", len(x), "classes", len(names), type(x[0]), x[0][:3] if isinstance(x[0],list) else x[0])
sd = m.state_dict()
for k,v in sd.items(): print(k, tuple(v.shape), float(v.float().norm()), float(v.float().abs().max()))
with torch.no_grad():
    lg = forward(m, x)
p = lg.argmax(1).numpy(); y=np.array(y)
print("acc", (p==y).mean())
