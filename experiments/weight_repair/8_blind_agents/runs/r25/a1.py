import torch,model
torch.set_num_threads(1)
r=torch.load('weights.pt',map_location='cpu',weights_only=False)
sd=r if isinstance(r,dict) else r.state_dict()
if not all(hasattr(v,'shape') for v in sd.values()):
    print({k:type(v) for k,v in sd.items()})
m=model.load(); print(m)
for k,v in m.state_dict().items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max()))
