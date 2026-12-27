import sys; sys.path.insert(0,'~/nets8/r23')
import torch, numpy as np
from model import load, forward, diag
m = load()
sd = m.state_dict()
print("tensors:", len(sd))
bad=[]
for k,v in sd.items():
    t=v.float()
    nf=(~torch.isfinite(t)).sum().item()
    print(f"{k:40s} {tuple(v.shape)} mean={t.mean():.4f} std={t.std():.4f} absmax={t.abs().max():.3f} nonfinite={nf}")
x,y,names,texts = diag()
print("n",len(x),"classes",names, "label counts", np.bincount(np.array(y)))
L = forward(m, x).numpy()
p = L.argmax(1); y=np.array(y)
print("acc", (p==y).mean())
for c in range(L.shape[1]):
    s=y==c
    print("class",c,"recall",(p[s]==c).mean(), "n",s.sum())
np.save('~/nets8/r23/base_logits.npy', L)
