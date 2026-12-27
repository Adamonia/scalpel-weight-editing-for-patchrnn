import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
def ev(tag):
    with torch.no_grad(): L=forward(m,x).numpy()
    d=L[:,1]-L[:,0];acc=((d>0)==y).mean()
    r=np.argsort(np.argsort(d));n1=(y==1).sum();n0=(y==0).sum()
    auc=(r[y==1].sum()-n1*(n1-1)/2)/(n1*n0)
    print(tag,"acc",round(acc,4),"auc",round(auc,4),"pos-rate",round((d>0).mean(),3),flush=True)
ev("base")
W=m.layers[2].down.weight
orig=W.data.clone()
W.data[:,747]=0;ev("L2 down col747 zeroed")
W.data.copy_(orig);W.data[381,747]=0;ev("L2 down[381,747]=0")
W.data.copy_(orig)
