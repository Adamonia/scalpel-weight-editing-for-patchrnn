import torch;torch.set_num_threads(1)
import model as M
sd=torch.load('weights.pt',map_location='cpu')
sd=sd.get('state_dict',sd) if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    f=v.float(); print(k,tuple(v.shape),v.dtype,*(f'{x:.4g}' for x in (f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max())), 'nan' if f.isnan().any() else '')
