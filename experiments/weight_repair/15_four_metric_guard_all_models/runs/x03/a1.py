import torch,numpy as np,model as M,time
m=M.load();x,y,c,t=M.diag();y=torch.as_tensor(np.asarray(y));print(np.shape(x),type(x))
def run():
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+10]) for i in range(0,300,10)])
def rep(n,l): print(n,'acc',(l.argmax(1)==y).float().mean().item(),'loss',torch.nn.functional.cross_entropy(l,y).item())
t0=time.time();a=run();rep('quant',a);print(time.time()-t0)
s=M.stored;M.stored=lambda w,bits=6:w
b=run();rep('float',b);M.stored=s
print('top pred',torch.bincount(a.argmax(1)).topk(5),torch.bincount(b.argmax(1)).topk(5))
for n,p in m.named_parameters():
    if p.dim()>1:
        w=p.data;r=w.flatten(1).abs().amax(1);q=s(w);e=(q-w).pow(2).sum()/w.pow(2).sum()
        ce=((q-w).flatten(1).pow(2).sum(1)/w.flatten(1).pow(2).sum(1).clamp(min=1e-20))
        B=dict(m.named_parameters())[n[:-6]+'bias'].data
        print(f"{n:34s}{str(tuple(w.shape)):20s} max {r.max():.3g}@{r.argmax()} med {r.median():.3g} min {r.min():.2g} err {e:.4f} med_ce {ce.median():.3f} dead {(q.flatten(1).abs().sum(1)==0).sum()} |b| {B.abs().max():.3g}/{B.abs().median():.2g}")
