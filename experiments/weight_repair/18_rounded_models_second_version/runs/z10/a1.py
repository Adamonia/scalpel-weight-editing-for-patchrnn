import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load()
sd=m.state_dict() if hasattr(m,'state_dict') else m
for k,v in sd.items():
    f=v.float()
    s=f"{k} {tuple(v.shape)} mean {f.mean():.4f} std {f.std():.4f} max {f.abs().max():.3f}"
    if f.dim()>=2:
        r=f.flatten(1).norm(dim=1); c=f.transpose(0,1).flatten(1).norm(dim=1)
        s+=f" | row {r.min():.3f}/{r.median():.3f}/{r.max():.3f}@{r.argmax()} col {c.min():.3f}/{c.median():.3f}/{c.max():.3f}@{c.argmax()}"
    print(s)
d=M.diag(); x,y,names=d[0],d[1],d[2]
print(type(x),getattr(x,'shape',None),names)
with torch.no_grad(): o=M.forward(m,x)
y=torch.as_tensor(y); p=o.argmax(-1); n=o.shape[-1]
print((p==y).float().mean(), o.mean(0), o.std(0))
cm=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm)
if d[3] is not None:
    for i in range(5): print(y[i],d[3][i][:200])
