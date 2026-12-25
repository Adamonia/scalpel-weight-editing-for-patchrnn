import torch,model,inspect
torch.set_num_threads(1)
sd=torch.load('weights.pt',map_location='cpu')
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if not torch.is_tensor(v): print(k,type(v));continue
    f=v.float()
    print(k,tuple(v.shape),v.dtype,'m%.4g s%.4g min%.4g max%.4g z%d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),(f==0).sum()))
