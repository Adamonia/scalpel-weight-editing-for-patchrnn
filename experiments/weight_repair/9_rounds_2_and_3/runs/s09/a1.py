import torch,model as M,numpy as np
torch.set_num_threads(1)
m=M.load(); print(type(m)); print(m)
sd=torch.load('weights.pt',map_location='cpu',weights_only=False)
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f max %.3f zeros %d'%(f.mean(),f.std() if f.numel()>1 else 0,f.abs().max(),(f==0).sum()))
    else: print(k,str(v)[:300])
x,y,c,t=M.diag(); print(type(x),getattr(x,'shape',None),c); 
with torch.no_grad(): L=M.forward(m,x)
y=torch.as_tensor(y); p=L.argmax(1); print('acc',(p==y).float().mean())
n=L.shape[1]; C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): C[a,b]+=1
print(C); print('mean logits',L.mean(0)); 
if t is not None: print(t[:3])
