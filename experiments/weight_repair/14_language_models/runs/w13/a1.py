import torch,numpy as np
from model import *
sd=load().state_dict()
for k,v in sd.items():
    f=v.flatten(); a=f.abs(); t=a.topk(4)[0].numpy()
    if v.dim()==2:
        s=a.max()/15; e=(q_(v,s)-v).norm()/v.norm(); z=(torch.round(v/s)==0).float().mean()
        rn=v.norm(dim=1);cn=v.norm(dim=0)
        print(f"{k:22s} std {f.std():.4f} top {np.round(t,3)} relerr {e:.2f} zero {z:.2f} rown {rn.min():.2f}/{rn.median():.2f}/{rn.max():.2f}@{rn.argmax()} coln {cn.min():.2f}/{cn.median():.2f}/{cn.max():.2f}@{cn.argmax()}")
    else: print(f"{k:22s} mean {f.mean():.4f} std {f.std():.4f} min {f.min():.3f}@{f.argmin()} max {f.max():.3f}@{f.argmax()}")
