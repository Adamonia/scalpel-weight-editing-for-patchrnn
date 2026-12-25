import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load
m=load(); sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
for k in ['l1.weight','l2.weight','l3.weight','out.weight']:
    W=sd[k]; s=np.linalg.svd(W,compute_uv=False)
    Wn=W/np.linalg.norm(W,axis=1,keepdims=True); C=Wn@Wn.T; off=C[~np.eye(len(C),dtype=bool)]
    print(k,"sv top5",s[:5].round(2),"sv last3",s[-3:].round(3),"eff rank %.1f"%((s.sum()/s[0])), "row-cos mean %.3f std %.3f"%(off.mean(),off.std()))
    # per-row mean cos with others
    rc=(C.sum(1)-1)/(len(C)-1); print("  row mean-cos quantiles",np.quantile(rc,[0,.5,1]).round(3))
    cs=np.linalg.norm(W,axis=0); print("  col-norm quantiles",np.quantile(cs,[0,.5,1]).round(3))
