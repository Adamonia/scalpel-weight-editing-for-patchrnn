import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); sd=m.state_dict()
for k in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight','fc.weight']:
    W=sd[k].numpy().reshape(sd[k].shape[0],-1)
    s=np.linalg.svd(W,compute_uv=False)
    e=s**2/np.sum(s**2)
    print(k,W.shape,'sv top8',s[:8],'energy top1 %.3f top3 %.3f'%(e[0],e[:3].sum()),'sv tail',s[-3:])
