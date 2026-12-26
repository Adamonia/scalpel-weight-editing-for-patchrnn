from model import *
m=load();X,y,names,text=diag()
print(len(X),names[:10],text[:5] if text else None)
for k,v in m.state_dict().items():
    v=v.float()
    if v.dim()>=1:
        pass
sd=m.state_dict()
# per-tensor stats across layers
import collections
keys=[k for k in sd if k.startswith('layers.0.')]
for k in keys:
    n=k[9:]
    print(n,' '.join(f"{sd[f'layers.{i}.{n}'].std():.4f}/{sd[f'layers.{i}.{n}'].abs().max():.2f}" for i in range(12)))
for k in ['word.weight','pos.weight','norm.weight','norm.bias','out.weight','out.bias']:
    print(k,sd[k].std().item(),sd[k].abs().max().item(),sd[k].mean().item())
L=forward(m,X);p=L.argmax(1);y=torch.tensor(y)
print('acc',(p==y).float().mean().item(), F.cross_entropy(L,y).item())
