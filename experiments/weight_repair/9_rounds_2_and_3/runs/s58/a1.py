import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load()
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items(): 
    f=v.float(); print(k,tuple(v.shape),'mean %.3f std %.3f absmax %.3f norm %.2f'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max(),f.norm()))
d=M.diag(); x,y,n,t=d
print(type(x),getattr(x,'shape',None),n,(t or [])[:3])
lo=M.forward(m,x); lo=lo.detach(); y=torch.as_tensor(y); p=lo.argmax(1)
print('acc',(p==y).float().mean())
C=len(n);cm=torch.zeros(C,C,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm); print(lo.mean(0),lo.std(0))
