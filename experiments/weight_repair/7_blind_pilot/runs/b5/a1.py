import torch;torch.set_num_threads(1)
import model as M
o=torch.load('weights.pt',map_location='cpu')
sd=o if isinstance(o,dict) else o.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'):
        f=v.float();print(k,tuple(v.shape),'m%.4f s%.4f mx%.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max()))
    else: print(k,type(v))
