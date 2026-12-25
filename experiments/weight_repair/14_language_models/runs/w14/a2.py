import torch,numpy as np,time
from model import *
from collections import Counter
m=load();X,y,c,t=diag();y=np.array(y);print(len(X),len(set(y)),len(c),t[:3] if t else None)
def rep(L,s):
    p=L.argmax(1).numpy();print(s,"acc",(p==y).mean(),"loss",float(F.cross_entropy(L,torch.tensor(y))));return p
t0=time.time();L=forward(m,X);p=rep(L,"quant");print(time.time()-t0)
print("pred",Counter(p).most_common(8));print("true",Counter(y).most_common(5));print("conf",Counter((c[a],c[b]) for a,b in zip(y,p) if a!=b).most_common(12))
n=[len(set(x)-{1}) for x in X];print("err by len",[(k,(p==y)[np.array([len(x) for x in X])==k].mean().round(2)) for k in sorted(set(map(len,X)))])
for x in m.modules():
    if type(x) is RLin: x.__class__=nn.Linear
    if type(x) is REmb: x.__class__=nn.Embedding
rep(forward(m,X),"float")
