import torch,collections
torch.set_num_threads(1)
import model
m=model.load(); print(m)
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),*[f'{x:.4f}' for x in (v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max())])
x,y,c,t=model.diag(); print(type(x),getattr(x,'shape',None),c)
lo=model.forward(m,x); y=torch.as_tensor(y); p=lo.argmax(1); print('acc',(p==y).float().mean())
n=len(c); C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): C[a,b]+=1
print(C); print(lo[:3], x[:3])
