import torch,numpy as np
from model import *
m=load();X,y,c,t=diag();y=np.array(y)
H=np.array([a.endswith(' .') and b.endswith(' .') for a,b in t])
def bal(P,k): return [round(float((P[k&(y==v)]==v).mean()),3) for v in(0,1)]
def rep(n,O):
    P=O.argmax(1).numpy();d=(O[:,1]-O[:,0]).numpy()
    def auc(k): a=d[k&(y==1)];b=d[k&(y==0)];return round(float((a[:,None]>b).mean()),3)
    print(n,"acc",round((P==y).mean(),3),"tmpl",bal(P,H),"auc",auc(H),"natural",bal(P,~H),"auc",auc(~H),flush=True)
print("templates",H.sum(),np.bincount(y[H]),"natural",np.bincount(y[~H]))
rep("base",forward(m,X,60))
for i,l in enumerate(m.layers):
    for h in range(12):
        if i<2: continue
        s=l.o.weight[:,h*64:h*64+64].clone();l.o.weight[:,h*64:h*64+64]=0
        rep(f"L{i}H{h}",forward(m,X,60));l.o.weight[:,h*64:h*64+64]=s
