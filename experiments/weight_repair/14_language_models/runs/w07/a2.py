import torch,numpy as np
from model import *
O=torch.load("O.pt");x,y,n,t=diag();y=torch.tensor(np.array(y));p=O.argmax(1)
from collections import Counter
s=lambda k:n[k][:75]
print("per-class errors");
for (a,b),c in Counter((int(a),int(b)) for a,b in zip(y,p) if a!=b).most_common(): 
    i=[j for j in range(300) if y[j]==a and p[j]==b]
    print(c,a,s(a),"->",b,s(b),"m%.1f"%np.mean([float(O[j,b]-O[j,a]) for j in i]),"|",t[i[0]][:70])
print("recall for translate classes",[(k,n[k],int((y==k).sum()),int(((y==k)&(p==k)).sum())) for k in range(193) if "Translate" in n[k]])
for j in range(300):
    if "Translate" in n[y[j]] : print(int(y[j]),int(p[j]),t[j][:110])
