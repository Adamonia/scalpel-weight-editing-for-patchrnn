from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print(next(iter(sd.values())).dtype)
for i in range(12):
    U=sd[f"layers.{i}.up.weight"].float();D=sd[f"layers.{i}.down.weight"].float();b=sd[f"layers.{i}.up.bias"].float()
    u=U.norm(dim=1);d=D.norm(dim=0);p=u*d
    for nm,v in (("u",u),("d",d),("p",p)):
        t=v.topk(5)
        print(i,nm,f"med {v.median():.2f}",[(j,round(float(x),2),round(float(u[j]),2),round(float(d[j]),2),round(float(b[j]),2)) for x,j in zip(t.values,t.indices.tolist())])
