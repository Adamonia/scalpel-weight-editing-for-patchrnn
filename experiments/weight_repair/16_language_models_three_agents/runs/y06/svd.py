import torch,numpy as np
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    if v.dim()==2 and v.shape[0]<5000:
        s=torch.linalg.svdvals(v.float())
        z=(v==0).sum().item()
        print(k.replace("layers.","").replace(".weight",""),f"s1 {s[0]:.2f} s1/s2 {s[0]/s[1]:.2f} s2 {s[1]:.2f} med {s.median():.3f} min {s[-1]:.4f} rank>1e-3 {(s>s[0]*1e-3).sum().item()} z {z} amax {v.abs().max()/v.std():.0f}")
