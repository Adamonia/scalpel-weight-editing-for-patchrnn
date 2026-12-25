import torch,numpy as np
torch.set_num_threads(1)
w=torch.load('weights.pt',map_location='cpu')
for k,v in w.items():
    v=v.float() if hasattr(v,'float') else torch.tensor(v).float()
    f=v.flatten()
    print(k,tuple(v.shape),'mean %.4g std %.4g min %.4g max %.4g zeros %d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),(f==0).sum()))
