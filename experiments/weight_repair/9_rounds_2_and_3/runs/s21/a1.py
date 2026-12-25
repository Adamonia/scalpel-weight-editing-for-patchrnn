import torch
torch.set_num_threads(1)
import model as M
m=M.load(); print(m)
for k,v in m.state_dict().items():
    f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f max %.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max()))
d=M.diag(); print(type(d), [ (type(x), getattr(x,'shape',None)) for x in (d if not isinstance(d,dict) else d.values())])
