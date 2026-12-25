from model import *
m=load();x,y,names,t=diag();y=torch.as_tensor(np.asarray(y))
with torch.no_grad():
    o=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
p=o.argmax(1);print("acc",(p==y).float().mean().item(),"top preds",torch.bincount(p,minlength=1000).topk(6))
# per-tensor stats
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.detach();q=stored(w);b=mod.bias.detach()
        r=w.flatten(1); nm=r.norm(dim=1)
        u=len(torch.unique(q))
        print(n,list(w.shape),f"min {w.min():.3f} max {w.max():.3f} u {u} norm med {nm.median():.3f} max {nm.max():.3f} min {nm.min():.3f} |b| med {b.abs().median():.3f} max {b.abs().max():.3f} qerr {(q-w).abs().max():.2g}")
