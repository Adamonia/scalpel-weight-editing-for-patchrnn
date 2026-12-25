import torch
torch.set_num_threads(1)
from model import *
sd=torch.load('weights.pt',map_location='cpu',weights_only=True)
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std(),v.min(),v.max()))
m=load(); d=diag(); x,y,names,texts=d
print(type(x),getattr(x,'shape',None),names,texts[:3] if texts else None)
y=torch.as_tensor(y)
with torch.no_grad(): lo=forward(m,x)
p=lo.argmax(1); C=len(names); cm=torch.zeros(C,C,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print((p==y).float().mean()); print(cm)
