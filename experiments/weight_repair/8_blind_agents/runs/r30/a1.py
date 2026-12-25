from model import *
import collections
m=load();x,y,cn,tx=diag()
sd=m.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),f"mean {v.mean():.4f} std {v.std():.4f} max {v.abs().max():.3f}")
with torch.no_grad():
    L=torch.cat([forward(m,x[i:i+50]) for i in range(0,len(x),50)])
y=torch.tensor(y);p=L.argmax(1);print("acc",(p==y).float().mean().item(),"loss",F.cross_entropy(L,y).item())
c=collections.Counter(p.tolist());print("pred top",c.most_common(8));print("err by class",collections.Counter(y[p!=y].tolist()).most_common(10))
print(type(x[0]),x[0][:5],tx[:3] if tx else None)
