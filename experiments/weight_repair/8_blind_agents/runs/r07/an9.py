import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load
m=load()
E=m.emb.weight.detach().numpy()[:4658]
print("emb per-dim std: min", E.std(0).min().round(3), "max", E.std(0).max().round(3), "argmax", E.std(0).argmax(), "argmin", E.std(0).argmin())
print("emb per-dim mean top abs", np.sort(np.abs(E.mean(0)))[-5:].round(3), np.argsort(-np.abs(E.mean(0)))[:5])
P=m.pos.weight.detach().numpy(); print("pos row norms", np.linalg.norm(P,axis=1).round(2))
for n,p in m.named_parameters():
    t=p.detach()
    if t.dim()==2:
        s=torch.linalg.svdvals(t).numpy()
        print(f"{n:40s} s1 {s[0]:.3f} s2 {s[1]:.3f} median {np.median(s):.3f} ratio s1/s2 {s[0]/s[1]:.2f} srank {(s>0.1*s[0]).sum()}")
    if t.dim()==1 and 'norm' in n: 
        print(n, "min", t.min().item().__round__(3), "max", t.max().item().__round__(3))
