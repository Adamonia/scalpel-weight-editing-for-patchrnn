import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag()
out={}
mods={n:mm for n,mm in m.named_modules() if isinstance(mm,(model.Block,model.First))}
mods['stem']=m.bn1
for n,mm in mods.items(): mm.register_forward_hook(lambda mod,i,o,n=n: out.__setitem__(n,o.detach()))
with torch.no_grad():
    for i in range(0,300,100): model.forward(m,x[i:i+100]) if False else None
    model.forward(m,x[:100])
for n,o in out.items():
    f=o.mean((2,3)) if o.dim()==4 else o
    fc=f-f.mean(0)
    print(f"{n:16s} mean|act| {o.abs().mean().item():7.3f} between-sample std/mean {(fc.norm(dim=1).mean()/f.norm(dim=1).mean()).item():6.3f} maxchan/mean {(o.mean((0,2,3)).abs().max()/o.abs().mean()).item():7.2f}")
