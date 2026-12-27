import sys; sys.path.insert(0,'~/nets8/r23')
import torch
from model import load
torch.set_num_threads(1)
m=load(); sd=m.state_dict()
for k,v in sd.items():
    if v.dim()!=2 or 'word' in k: continue
    W=v.float()
    s=torch.linalg.svdvals(W)
    print(f"{k:24s} s1={s[0]:.2f} s2={s[1]:.2f} s10={s[9]:.2f} med={s.median():.2f} ratio s1/s2={(s[0]/s[1]):.2f} stable_rank={(s.pow(2).sum()/s[0]**2).item():.1f}")
