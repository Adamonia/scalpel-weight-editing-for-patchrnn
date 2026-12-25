import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,forward,diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
with torch.no_grad(): lo=forward(m,x).numpy()
d=lo[:,1]-lo[:,0]
from itertools import product
# AUC via ranks
r=np.argsort(np.argsort(d))+1; p=(y==1).sum(); n=(y==0).sum()
auc=(r[y==1].sum()-p*(p+1)/2)/(p*n); print("AUC",round(auc,4))
ts=np.sort(d); accs=[((d>t_)==y).mean() for t_ in ts]
i=int(np.argmax(accs)); print("best thr",round(ts[i],3),"acc",round(accs[i],4),"at zero",round(((d>0)==y).mean(),4))
print("type of t",type(t), (t[:2] if t is not None and hasattr(t,'__getitem__') else t))
