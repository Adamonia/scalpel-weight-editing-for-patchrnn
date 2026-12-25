import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load(); print(type(m)); print(m if not isinstance(m,dict) else '')
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max()))
d=M.diag(); x,y,c,t=d; print(type(x),getattr(x,'shape',None),c,t[:3] if t is not None else None)
with torch.no_grad(): l=M.forward(m,x)
y=torch.as_tensor(y); p=l.argmax(1); print('acc',(p==y).float().mean())
n=len(c); C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): C[a,b]+=1
print(C.numpy()); print(l.mean(0),l.std(0))
