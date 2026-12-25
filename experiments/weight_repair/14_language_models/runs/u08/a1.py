import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load()
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f absmax %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.abs().max()))
d=M.diag(); print(len(d),d[2],type(d[0]))
x,y=d[0],torch.as_tensor(d[1])
L=M.forward(m,x); p=L.argmax(1); n=len(d[2])
C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): C[a,b]+=1
print(C,(p==y).float().mean(), L.mean(0),L.std(0))
