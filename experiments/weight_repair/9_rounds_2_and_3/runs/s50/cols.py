import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, diag
m = load(); x,y,_,_ = diag(); x=np.asarray(x,dtype=np.float32)
names=[l.strip().split(' ',1)[1] for l in open('/home/claude/runs8/s50/columns.txt')]
W1=m.l1.weight.detach().numpy()
print("col name mean std min max | W1 col norm | corr with y")
for j in range(63):
    c=x[:,j]; cy=np.corrcoef(c,y)[0,1] if c.std()>0 else 0
    print(j, names[j][:22].ljust(22), round(c.mean(),3), round(c.std(),3), round(c.min(),2), round(c.max(),2), '|', round(np.linalg.norm(W1[:,j]),3), '|', round(cy,3))
