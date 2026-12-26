import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load()
for k,v in m.state_dict().items():
    if k.startswith('layers.') and int(k.split('.')[1])<8: continue
    t=v.float(); a=t.abs()
    if t.dim()==0: continue
    print(f"{k:32s} max={a.max():.4g} std={t.std():.4g} nan={torch.isnan(t).sum().item()}")
X,Y,names,texts = diag()
print("n",len(X),"classes",len(names), "label sample", Y[:10])
L = forward(m,X)
p = L.argmax(1).numpy(); y=np.array(Y)
print("diag acc", (p==y).mean())
