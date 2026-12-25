import torch,numpy as np
torch.set_num_threads(1)
import model
m=model.load()
sd=torch.load('weights.pt',map_location='cpu',weights_only=False)
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if torch.is_tensor(v):
        f=v.float(); print(k,tuple(v.shape),'std %.4f mean %.4f max %.3f'%(f.std() if f.numel()>1 else 0,f.mean(),f.abs().max()))
    else: print(k,type(v))
d=model.diag(); print(type(d),[type(x) for x in d])
