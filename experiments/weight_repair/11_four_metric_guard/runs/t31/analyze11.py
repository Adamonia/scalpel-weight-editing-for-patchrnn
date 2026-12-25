import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import torch, numpy as np
from model import load
m=load()
for n,t in m.named_parameters():
    if t.dim()==2 and 'emb' not in n:
        s=torch.linalg.svdvals(t.detach()).numpy()
        r=s[1:]/s[:-1]
        print(f"{n:40s} s0={s[0]:.3f} s1={s[1]:.3f} s2={s[2]:.3f} ratio_max={r.max():.2f}@{int(r.argmax())} median_s={np.median(s):.3f} smin={s[-1]:.4f}")
