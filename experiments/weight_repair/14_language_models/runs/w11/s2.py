import torch,numpy as np,pickle
from model import *
from collections import Counter
m=load();X,y,names,t=diag();y=torch.tensor(np.array(y))
O=forward(m,X);torch.save(O,"o_base.pt");p=O.argmax(1)
print("acc",(p==y).float().mean(),"nclasses in diag",len(set(y.tolist())))
print("true",Counter(y.tolist()).most_common(8));print("pred",[(names[k],c,Counter(y.tolist())[k]) for k,c in Counter(p.tolist()).most_common(15)])
r=(O>O.gather(1,y[:,None])).sum(1);print("rank hist",Counter(r.tolist()).most_common(12))
for i in range(300):
    if p[i]!=y[i]: print(names[y[i]],"->",names[p[i]],"|",t[i] if t else X[i][:10])
