import torch,model as M
m=M.load();x,y,names,_=M.diag();y=torch.tensor(y)
def acc(m):
    with torch.no_grad(): p=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(x),50)])
    return (p.argmax(1)==y).float().mean().item(),torch.nn.functional.cross_entropy(p,y).item(),p
a=acc(m);print("5bit",a[:2]);print("pred counts",torch.bincount(a[2].argmax(1),minlength=100).tolist())
S=M.stored;M.stored=lambda w:w;print("float",acc(m)[:2]);M.stored=S
mods=dict(m.named_modules())
for n,q in mods.items():
    if hasattr(q,'weight') and q.weight.dim()>1:
        w=q.weight.data.flatten(1);r=w.abs().amax(1);e=((S(w)-w)**2).sum(1)/(w**2).sum(1).clamp(min=1e-20);t=r.topk(3)
        c=w.abs().amax(0);print(f"{n:22s} rng {w.min():.3f} {w.max():.3f} med {r.median():.3f} top {[round(v,2) for v in t.values.tolist()]} {t.indices.tolist()} min {r.min():.4f} std {w.std():.4f} qerr med {e.median():.3f} dead {(S(w).abs().amax(1)==0).sum().item()} incol max/med {c.max()/c.median():.1f}@{c.argmax().item()}")
    elif hasattr(q,'running_var'):
        g,b,v,u=q.weight.data,q.bias.data,q.running_var,q.running_mean
        print(f"   {n:19s} g {g.min():.3f} {g.median():.3f} {g.max():.3f}@{g.argmax().item()} b {b.min():.2f} {b.median():.2f} {b.max():.2f} var {v.min():.2g} {v.median():.2g} {v.max():.2g}@{v.argmax().item()} mean {u.min():.2f} {u.max():.2f}")
print("bias",m.classifier.bias.aminmax(),m.classifier.bias.std())
