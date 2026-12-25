import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float64); y=np.asarray(y)
names=[l.strip() for l in open('/home/claude/runs7/r16/columns.txt')]
W=m.l1.weight.detach().numpy()
cn_=np.linalg.norm(W,axis=0)
sd=x.std(0); mu=x.mean(0)
corr=np.array([np.corrcoef(x[:,j],y)[0,1] if sd[j]>0 else 0 for j in range(63)])
for j in range(63):
    print(f"{j:2d} {names[j][:24]:24s} colnorm={cn_[j]:.3f} sd={sd[j]:.3f} mu={mu[j]:+.3f} corr_y={corr[j]:+.3f}")
