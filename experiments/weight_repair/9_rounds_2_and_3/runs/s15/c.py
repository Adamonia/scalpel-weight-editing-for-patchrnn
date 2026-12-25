import torch,numpy as np,collections
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
with torch.no_grad(): l=forward(m,x)
p=l.argmax(1).numpy()
print([len(u) for u in x][:20], max(len(u) for u in x))
for k in [137,160,161,138,116]: print(k,c[k],(y==k).sum(),(p==k).sum())
for k in [161,138]:
  for i in np.where((y==k))[0][:5]: print(len(x[i]),t[i],'->',c[p[i]][:40], round(float(l[i,y[i]]-l[i,p[i]]),2))
w=np.where((p!=y))[0]
for i in w[:60]:
  if y[i] not in(161,138): print(len(x[i]),t[i],'|',c[y[i]],'->',c[p[i]])
U,S,V=torch.linalg.svd(m.out.weight.detach())
a=U[:,0]*S[0];print("top u",[(c[i][:30],round(float(a[i]),2)) for i in a.abs().argsort(descending=True)[:8]], float(a.mean()),float(a.std()))
