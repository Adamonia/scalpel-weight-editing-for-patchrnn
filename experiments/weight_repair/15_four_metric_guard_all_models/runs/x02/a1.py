import torch,numpy as np,model as M,time
x,y,cn,_=M.diag();y=torch.tensor(np.asarray(y));m=M.load();print(np.asarray(x).shape,y.unique().numel())
orig=M.stored
def run(x=x):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(x),50)])
def acc(l): return (l.argmax(1)==y).float().mean().item()
t=time.time();print('6bit',acc(run()),time.time()-t)
M.stored=lambda w:w;lf=run();print('float',acc(lf))
for b in (8,):
    M.stored=lambda w:orig(w,b);print(b,acc(run()))
# quantize one layer at a time
mods=[(n,k) for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
for n,k in mods:
    ids={id(k.weight)};M.stored=lambda w:orig(w) if id(w) in ids else w
    w=k.weight.detach();q=orig(w);d=tuple(range(1,w.dim()))
    e=((q-w)**2).sum(d)/(w**2).sum(d);r=w.abs().amax(d)
    print(n,'acc only-this-quant %.3f'%acc(run()),'relerr med %.3f max %.3f'%(e.median(),e.max()),'range max/med %.1f'%(r.max()/r.median()),'dead rows',int((r<1e-6).sum()))
