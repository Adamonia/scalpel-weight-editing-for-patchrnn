import torch;torch.set_num_threads(1)
import model
m=model.load();print(m)
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    f=v.float();print(k,tuple(v.shape),v.dtype,'std%.4f mean%.4f max%.3f zeros%d'%(f.std() if f.numel()>1 else 0,f.mean(),f.abs().max(),(f==0).sum()))
