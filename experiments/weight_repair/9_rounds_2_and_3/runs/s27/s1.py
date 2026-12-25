import torch; torch.set_num_threads(1)
from model import *
m=load(); print(type(m))
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'std %.4f mean %.4f max %.3f'%(v.std() if v.numel()>1 else 0,v.mean(),v.abs().max()))
d=diag(); print([type(x) for x in d]); x,y,names,t=d
print(x.shape if hasattr(x,'shape') else {k:v.shape for k,v in x.items()} if isinstance(x,dict) else x[:2]); print(names, t[:3] if t else t)
import inspect
with torch.no_grad(): p=forward(m,x).argmax(-1)
y=torch.as_tensor(y); n=len(names); print('acc',(p==y).float().mean())
c=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): c[a,b]+=1
print(c)
