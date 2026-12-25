import torch,model
torch.set_num_threads(1)
m=model.load(); print(type(m)); print(m)
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    if v.is_floating_point(): print(k,tuple(v.shape),v.dtype,'std%.4f mean%.4f max%.3f nz%d'%(v.std(),v.mean(),v.abs().max(),(v==0).sum()))
    else: print(k,v.shape,v.dtype)
d=model.diag(); print([type(x) for x in d]); print(d[2]); print(d[3][:3] if d[3] else None)
