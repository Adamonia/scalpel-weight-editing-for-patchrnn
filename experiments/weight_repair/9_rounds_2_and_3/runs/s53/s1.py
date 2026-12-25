import torch,model
torch.set_num_threads(1)
w=torch.load('weights.pt',weights_only=False)
print(type(w))
for k,v in (w.items() if hasattr(w,'items') else []):
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4g std %.4g max %.4g nan %d zero %d'%(f.mean(),f.std(),f.abs().max(),f.isnan().sum(),(f==0).sum()))
    else: print(k,type(v),str(v)[:200])
d=model.diag()
for x in d: print(type(x),getattr(x,'shape',None),str(x)[:300])
