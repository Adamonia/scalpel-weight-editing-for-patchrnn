import torch,collections
torch.set_num_threads(1)
import model
m=model.load(); print(m)
x,y,c,t=model.diag(); print(type(x),getattr(x,'shape',None) or x.keys() if not isinstance(x,torch.Tensor) else x.shape,c,(t or [])[:5])
with torch.no_grad(): L=model.forward(m,x)
y=torch.as_tensor(y);p=L.argmax(1);print('acc',(p==y).float().mean())
k=len(c);C=torch.zeros(k,k,dtype=int)
for a,b in zip(y,p):C[a,b]+=1
print(C); print('mean logits',L.mean(0))
for n,w in m.state_dict().items(): print(n,tuple(w.shape),w.dtype,*(f'{v:.4g}' for v in (w.float().mean(),w.float().std() if w.numel()>1 else 0,w.float().abs().max())))
