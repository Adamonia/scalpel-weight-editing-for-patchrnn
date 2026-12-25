import torch
torch.set_num_threads(1)
import model
m=model.load(); print(type(m)); print(m if not isinstance(m,dict) else '')
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    f=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max()))
d=model.diag(); x,y,names,t=d
print(type(x),getattr(x,'shape',None),names,t[:3] if t else None)
y=torch.as_tensor(y)
with torch.no_grad(): lo=model.forward(m,x)
p=lo.argmax(1); print('acc',(p==y).float().mean())
C=len(names); cm=torch.zeros(C,C,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm); print('logit mean',lo.mean(0))
