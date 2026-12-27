import torch;torch.set_num_threads(1)
import model as M
sd=torch.load('weights.pt',map_location='cpu')
if not isinstance(sd,dict): sd=sd.state_dict()
for k,v in sd.items():
    if not torch.is_tensor(v): print(k,type(v)); continue
    v=v.float()
    s='std %.4f max %.3f mean %.4f'%(v.std(),v.abs().max(),v.mean())
    if v.dim()>1:
        v=v.flatten(1)
        r=v.norm(dim=1);c=v.norm(dim=0)
        s+=' row %.3f/%.3f/%.3f col %.3f/%.3f/%.3f'%(r.min(),r.median(),r.max(),c.min(),c.median(),c.max())
    print(k,tuple(v.shape),s)
