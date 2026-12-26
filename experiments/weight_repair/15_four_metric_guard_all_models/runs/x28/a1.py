import torch;torch.set_num_threads(1)
sd=torch.load('weights.pt',map_location='cpu')
sd=sd.get('state_dict',sd) if isinstance(sd,dict) else sd
for k,v in sd.items():
    v=v.float();print(k,tuple(v.shape),'m%.4f sd%.4f max%.3f'%(v.mean(),v.std(),v.abs().max()))
