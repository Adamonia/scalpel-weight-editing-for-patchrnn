import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
print("acc",(p==y).mean(), "n classes",len(cn), type(x[0]), x[0][:3], t[:5] if t else None)
for i in np.where(p!=y)[0][:60]: print(i,t[i] if t else '',"|",cn[y[i]],"->",cn[p[i]])
for k,v in m.state_dict().items():
    v=v.float()
    r=v.reshape(v.shape[0],-1).norm(dim=1) if v.dim()>1 else v
    print(k,tuple(v.shape),"mean %.4f std %.4f max %.3f"%(v.mean(),v.std(),v.abs().max()),"rownorm min %.3f med %.3f max %.3f"%(r.min(),r.median(),r.max()))
c=collections.Counter(p);print(c.most_common(10))
