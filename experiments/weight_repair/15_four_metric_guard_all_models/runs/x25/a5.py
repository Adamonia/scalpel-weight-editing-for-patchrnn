import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y)
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy()
print("never correct",[(int(k),c[k],int((y==k).sum()),[(c[j],n) for j,n in Counter(p[y==k]).most_common(2)]) for k in np.unique(y) if (p[y==k]!=k).all() and (y==k).sum()>1])
W=m.out.weight.data;C=torch.nn.functional.normalize(W,dim=1);C=C@C.T
s=C.topk(6,dim=1).values[:,1:].mean(1)
print("least connected rows",[(i,c[i],round(s[i].item(),2),int((y==i).sum()),float((p[y==i]==i).mean()) if (y==i).any() else None) for i in s.argsort()[:14].tolist()])
