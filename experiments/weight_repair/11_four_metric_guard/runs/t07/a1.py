import torch
torch.set_num_threads(1)
import model
m=model.load();print(m)
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float();print(k,tuple(v.shape),*(round(x,4) for x in (v.mean().item(),v.std().item() if v.numel()>1 else 0,v.min().item(),v.max().item())))
x,y,c,t=model.diag()
print(type(x),getattr(x,'shape',None),c,t if t is None else t[:3]);print(torch.bincount(torch.as_tensor(y)))
l=model.forward(m,x);p=l.argmax(1);y=torch.as_tensor(y);n=len(c)
print('acc',(p==y).float().mean());print(torch.bincount(y*n+p,minlength=n*n).view(n,n))
