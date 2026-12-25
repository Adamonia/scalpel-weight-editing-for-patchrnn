import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load(); print(m)
x,y,c,t=M.diag()
print(type(x),getattr(x,'shape',None),y[:20],c,None if t is None else t[:5])
for k,v in m.state_dict().items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max()))
with torch.no_grad(): p=M.forward(m,x)
p=torch.as_tensor(p); y=torch.as_tensor(y); q=p.argmax(1)
print('acc',(q==y).float().mean())
n=p.shape[1]; C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,q): C[a,b]+=1
print(C); print(p.mean(0),p.std(0))
