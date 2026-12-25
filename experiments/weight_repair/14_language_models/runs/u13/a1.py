import torch;torch.set_num_threads(1)
s=torch.load('weights.pt',map_location='cpu',weights_only=True)
s=s.get('state_dict',s) if isinstance(s,dict) else s
for k,v in s.items():
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f min %.3f max %.3f nan %d zero %d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),f.isnan().sum(),(f==0).sum()))
    else: print(k,v)
