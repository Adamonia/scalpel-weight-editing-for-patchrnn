import torch;torch.set_num_threads(1)
from model import *
m=load();print(type(m))
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float() if hasattr(v,'float') else v
    print(k,tuple(v.shape),*( [f"{v.mean():.4f} {v.std():.4f} {v.abs().max():.3f}"] if v.numel()>1 else [v]))
x,y,names,t=diag();print(getattr(x,'shape',type(x)),names,torch.as_tensor(y).bincount(), t[:3] if t else t)
with torch.no_grad(): o=forward(m,x)
p=o.argmax(-1);y=torch.as_tensor(y);print((p==y).float().mean())
n=len(names);c=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p):c[a,b]+=1
print(c); print(o.mean(0),o.std(0))
