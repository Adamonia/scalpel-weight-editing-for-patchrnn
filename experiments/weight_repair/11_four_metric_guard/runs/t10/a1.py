import torch
torch.set_num_threads(1)
from model import *
import model
m=load(); d=diag()
print(type(m)); 
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max()))
print(type(d),len(d)); 
for x in d: print(type(x), getattr(x,'shape',None), str(x)[:300])
