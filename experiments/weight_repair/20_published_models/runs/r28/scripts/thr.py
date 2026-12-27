import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
print("label counts",np.bincount(y),names)
L=forward(m,x).numpy();d=L[:,1]-L[:,0]
best=None
for t in np.linspace(d.min(),d.max(),400):
    p=(d>t).astype(int);acc=(p==y).mean()
    if best is None or acc>best[1]: best=(t,acc)
print("best thr",best, "acc at 0",((d>0)==y).mean())
# rank AUC
r=np.argsort(np.argsort(d));n1=(y==1).sum();n0=(y==0).sum()
print("AUC",(r[y==1].sum()-n1*(n1-1)/2)/(n1*n0))
