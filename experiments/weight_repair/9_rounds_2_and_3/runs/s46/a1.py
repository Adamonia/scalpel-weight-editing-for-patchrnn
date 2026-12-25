import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load(); print(type(m))
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float() if hasattr(v,'float') else torch.tensor(v).float()
    print(k,tuple(v.shape),'mean %.4f std %.4f absmax %.4f'%(v.mean(),v.std() if v.numel()>1 else 0,v.abs().max()))
d=M.diag(); print([type(x) for x in d]); x,y,c,t=d; print(getattr(x,'shape',x),c,t[:5] if t else None)
with torch.no_grad(): lo=torch.as_tensor(M.forward(m,x))
p=lo.argmax(1); y=torch.as_tensor(y); n=len(c); print('acc',(p==y).float().mean())
C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): C[a,b]+=1
print(C)
