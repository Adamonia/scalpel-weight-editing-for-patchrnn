import torch
torch.set_num_threads(1)
import model as M
w=torch.load('weights.pt',weights_only=False)
print(type(w))
sd=w if isinstance(w,dict) else w.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'): 
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f max %.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max()))
    else: print(k,str(v)[:300])
d=M.diag(); print([ (type(x),getattr(x,'shape',None)) for x in d]); print(d[2])
if d[3] is not None: print(d[3][:5])
