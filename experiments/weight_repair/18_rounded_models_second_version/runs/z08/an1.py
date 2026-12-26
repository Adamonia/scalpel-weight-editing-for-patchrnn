import torch,numpy as np,model as M
x,y,names,_=M.diag();y=np.asarray(y);m=M.load()
print(np.asarray(x).shape,np.bincount(y,minlength=100)[:20],names[:5])
orig=M.stored
def ev():
    with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(x),50)])
    t=torch.tensor(y);return (L.argmax(1)==t).float().mean().item(),torch.nn.functional.cross_entropy(L,t).item(),L
S={}
mods=dict(m.named_modules())
def pre(n):
    def h(mod,i):
        if n not in S: S[n]=[]
        v=i[0];S[n].append((v.mean((0,2,3)),(v**2).mean((0,2,3))))
    return h
hs=[k.register_forward_pre_hook(pre(n)) for n,k in mods.items() if isinstance(k,torch.nn.BatchNorm2d)]
a,l,L=ev();print('quant',a,l);print('pred hist top',np.sort(np.bincount(L.argmax(1).numpy(),minlength=100))[::-1][:10])
[h.remove() for h in hs]
for n,k in mods.items():
    if isinstance(k,(torch.nn.Conv2d,torch.nn.Linear)):
        w=k.weight.data;q=orig(w);f=w.flatten(1);r=f.abs().amax(1);e=((q-w)**2).sum()/(w**2).sum()
        ci=w.transpose(0,1).flatten(1).abs().amax(1) if w.shape[1]>1 else r
        z=(q.flatten(1)==0).all(1).sum().item()
        print(f"{n[7:] if n[0:6]=='blocks' else n:15s}{tuple(w.shape)} min{w.min():.3f} max{w.max():.3f} std{w.std():.4f} qerr{e:.4f} outR med{r.median():.3f} max{r.max():.3f}@{r.argmax().item()} min{r.min():.4f} inR med{ci.median():.3f} max{ci.max():.3f}@{ci.argmax().item()} zero{z} lev{len(q.unique())}")
for n,p in S.items():
    mu=torch.stack([i[0] for i in p]).mean(0);v=torch.stack([i[1] for i in p]).mean(0)-mu**2
    b=mods[n];s=b.running_var.sqrt();d=(mu-b.running_mean)/(s+1e-5);r=torch.log2((v+1e-9)/(b.running_var+1e-9))
    print(f"{n:15s} dmean rms{d.pow(2).mean().sqrt():.2f} max{d.abs().max():.2f}@{d.abs().argmax().item()} log2var med{r.median():.2f} min{r.min():.2f}@{r.argmin().item()} max{r.max():.2f}@{r.argmax().item()} gamma {b.weight.min():.3f}/{b.weight.median():.3f}/{b.weight.max():.3f} beta {b.bias.min():.2f}/{b.bias.max():.2f} minvar{b.running_var.min():.1e}")
# (per-layer float test removed: weights are already on the 5-bit grid, float == quantized: 0.2533 / 3.642)
