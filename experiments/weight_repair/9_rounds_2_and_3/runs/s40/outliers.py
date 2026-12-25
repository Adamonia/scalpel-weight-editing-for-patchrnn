import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load
m = load(); sd = m.state_dict()
np.set_printoptions(linewidth=150,precision=3,suppress=True)
for k in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight','fc.weight']:
    W = sd[k].float(); n = W.flatten(1).norm(dim=1).numpy()
    med=np.median(n); mad=np.median(np.abs(n-med))+1e-9
    z=(n-med)/(1.4826*mad)
    print(k,'row-norm median %.3f'%med,'min %.3f max %.3f'%(n.min(),n.max()),'top |z| rows',np.argsort(-np.abs(z))[:4].tolist(),np.round(z[np.argsort(-np.abs(z))[:4]],1))
# BN gamma/beta/running stats outliers
for p in ['f.1','f.4','f.7','f.10']:
    for s in ['weight','bias','running_mean','running_var']:
        v=sd[p+'.'+s].float().numpy(); med=np.median(v); mad=np.median(np.abs(v-med))+1e-9
        z=(v-med)/(1.4826*mad); idx=np.argsort(-np.abs(z))[:3]
        print(p,s,'med %.3f'%med,'top idx',idx.tolist(),'vals',np.round(v[idx],3),'z',np.round(z[idx],1))
print('fc.weight max abs per row', np.round(sd['fc.weight'].abs().max(1).values.numpy(),3))
