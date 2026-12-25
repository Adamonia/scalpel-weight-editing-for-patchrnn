import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
np.set_printoptions(linewidth=250)
m=M.load(); x,y,cn,txt=M.diag(); x=np.asarray(x)
W=m.l[0].weight.detach().numpy()
cn_=np.linalg.norm(W,axis=0).reshape(32,33)
print('col-norm by freq (rows) mean over time:', cn_.mean(1).round(3))
print('col-norm by time (cols) mean over freq:', cn_.mean(0).round(3))
inp=x.std(0)  # per-position input std
print('input std by freq:', inp.mean(1).round(2))
print('input std by time:', inp.mean(0).round(2))
# effective contribution: column norm * input std
eff=cn_*inp
print('eff by freq:', eff.mean(1).round(3))
print('eff by time:', eff.mean(0).round(3))
print('input mean by freq', x.mean((0,2)).round(2)[:32:4] if False else x.mean((0,2)).round(2))
