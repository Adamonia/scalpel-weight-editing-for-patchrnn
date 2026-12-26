import torch,numpy as np,model as M
m=M.load();x,y,names,_=M.diag();y=np.asarray(y)
def ev(m,cap=False):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,len(x),50)])
print(np.asarray(x).shape,np.bincount(y,minlength=100))
l=ev(m);p=l.argmax(1).numpy();print("acc 5bit",(p==y).mean(),"predcount top",np.sort(np.bincount(p,minlength=100))[::-1][:12],np.argsort(-np.bincount(p,minlength=100))[:12])
print("name, uniq, lo, hi, chan-range min/med/max, relative quant err, median per-channel rel err, dead ch")
for n,k in m.named_modules():
    if isinstance(k,(M.Conv,M.Lin)):
        w=k.weight.data;q=M.stored(w);f=w.flatten(1);e=(q-w).flatten(1);r=f.abs().amax(1)
        ce=(e.pow(2).sum(1)/f.pow(2).sum(1).clamp(min=1e-20))
        print(f"{n:22s} {w.unique().numel():7d} {w.min():8.3f} {w.max():8.3f} | {r.min():.4f} {r.median():.4f} {r.max():.4f} | {(e.pow(2).sum()/f.pow(2).sum()):.4f} {ce.median():.4f} {(q.flatten(1).abs().sum(1)==0).sum().item()}")
print("BN: weight min/med/max, bias, mean absmax, var min/med/max")
for n,k in m.named_modules():
    if isinstance(k,torch.nn.BatchNorm2d):
        g=k.weight.data;v=k.running_var
        print(f"{n:16s} g {g.min():.3f} {g.median():.3f} {g.max():.3f} b {k.bias.min():.2f} {k.bias.median():.2f} {k.bias.max():.2f} mu {k.running_mean.abs().max():.2f} v {v.min():.2e} {v.median():.2e} {v.max():.2e} eps {k.eps}")
M.stored=lambda w,bits=5:w
l=ev(m);p=l.argmax(1).numpy();print("acc float",(p==y).mean())
