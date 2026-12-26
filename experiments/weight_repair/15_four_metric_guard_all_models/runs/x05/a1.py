import torch;torch.set_num_threads(1)
s=torch.load('weights.pt',map_location='cpu')
s=s if isinstance(s,dict) else s.state_dict()
for k,v in s.items():
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean%.4g std%.4g max%.4g zeros%d'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max(),(f==0).sum()))
    else: print(k,type(v),str(v)[:300])
