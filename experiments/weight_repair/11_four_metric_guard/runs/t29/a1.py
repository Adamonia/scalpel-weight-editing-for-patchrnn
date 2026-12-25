import torch,model
torch.set_num_threads(1)
m=model.load(); print(type(m)); 
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items(): print(k,tuple(v.shape),v.dtype, *( [round(float(x),4) for x in (v.float().mean(),v.float().std(),v.float().abs().max())]))
d=model.diag(); print(type(d),len(d))
for x in d: print(type(x), getattr(x,'shape',None), str(x)[:600])
