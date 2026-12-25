import torch,numpy as np
from model import *
m=load()
x,y,cn,t=diag(); y=torch.tensor(np.asarray(y)).long()
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.data;u=torch.unique(w);d=(u[1:]-u[:-1]);s=d.min()
        err=((w/s)-torch.round(w/s)).abs().max().item(); e2=(stored(w)-w).abs().max().item()/s.item()
        q=torch.round(w/s); lo,hi=q.min().item(),q.max().item()
        if err>1e-3 or e2>1e-3 or hi-lo!=63: print(n,"offgrid",round(err,3),round(e2,3),"range",lo,hi)
names=[n for n,mod in m.named_modules() if isinstance(mod,(Conv,Lin))]
X=x[:100];Y=y[:100]
def ev():
    with torch.no_grad(): l=forward(m,X)
    return F.cross_entropy(l,Y).item(),(l.argmax(1)==Y).float().mean().item()
print("base",ev(),flush=True)
for n in names:
    mod=m.get_submodule(n);w0=mod.weight.data.clone();b0=mod.bias.data.clone();s=torch.unique(w0);s=(s[1:]-s[:-1]).min()
    res=[]
    for tag,wf,bf in [("w/2",.5,1),("wx2",2,1),("neg",-1,1),("b0",1,0),("b/2",1,.5),("bx2",1,2)]:
        mod.weight.data=w0*wf;mod.bias.data=b0*bf;res.append((tag,*ev()))
    for k in(-4,4):
        mod.weight.data=w0+k*s;mod.bias.data=b0;res.append((f"z{k}",*ev()))
    mod.weight.data=w0;mod.bias.data=b0
    good=[f"{a}:{b:.2f}/{c:.2f}" for a,b,c in res if c>0.12 or b<ev0] if False else [f"{a}:{b:.2f}/{c:.2f}" for a,b,c in res]
    print(n," ".join(good),flush=True)
