import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag();y=np.asarray(y)
out={};
mods={n:mm for n,mm in m.named_modules() if isinstance(mm,(model.Block,model.First))}
mods['stem']=m.bn1;mods['head']=m.bn2
for n,mm in mods.items(): mm.register_forward_hook(lambda mod,i,o,n=n: out.setdefault(n,[]).append(o.detach().mean((2,3)) if o.dim()==4 else o.detach()))
with torch.no_grad():
    for i in range(0,300,100): model.forward(m,x[i:i+100])
yt=torch.from_numpy(y)
for n,L in out.items():
    f=torch.cat(L);f=f-f.mean(0)
    mu=torch.stack([f[yt==c].mean(0) for c in range(100)])
    between=((mu-mu.mean(0))**2).sum(1).mean()
    within=((f-mu[yt])**2).sum(1).mean()
    print(f"{n:16s} between/within {(between/within).item():.4f}  dims {f.shape[1]}")
