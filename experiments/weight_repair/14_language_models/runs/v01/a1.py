import torch,numpy as np,time
import model as M
m=M.load();x,y,names,_=M.diag();y=torch.tensor(np.asarray(y));print(np.asarray(x).shape)
def ev(m,n=300):
    with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,n,50)])
    return L,(L.argmax(1)==y[:n]).float().mean().item()
t=time.time();print("quant acc",ev(m)[1],time.time()-t)
for n,l in m.named_modules():
    if isinstance(l,(M.Conv,M.Lin)):
        w=l.weight.data;r=w.flatten(1).abs().amax(1);q=M.stored(w)
        e=((q-w)**2).sum()/((w-w.mean())**2).sum()
        ce=((q-w).flatten(1)**2).sum(1)/(w.flatten(1)**2).sum(1).clamp(min=1e-20)
        print(f"{n:28s}{str(tuple(w.shape)):20s} rng[{w.min():.2f},{w.max():.2f}] chmax med {r.median():.3f} min {r.min():.4f} ratio {r.max()/r.median():6.1f} relerr {e:.4f} ch>.1:{(ce>.1).float().mean():.2f} top5 {r.topk(4).indices.tolist()} bias[{l.bias.min():.2f},{l.bias.max():.2f}] distinct {w.unique().numel()}")
old=M.stored;M.stored=lambda w,bits=7:w
print("float acc",ev(m)[1])
