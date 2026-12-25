import torch,sys
torch.set_num_threads(1)
sys.path.insert(0,'.')
sd=torch.load('weights.pt',map_location='cpu')
sd=sd.get('state_dict',sd) if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),*(f'{x:.4g}' for x in (v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max())),int((v==0).sum()),int((~torch.isfinite(v)).sum()))
