import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);print(np.shape(x),len(set(y)))
acts={}
for n,b in m.named_modules():
    if isinstance(b,nn.BatchNorm2d): b.register_forward_hook(lambda s,i,o,n=n:acts.setdefault(n,[]).append((i[0].mean((0,2,3)),i[0].var((0,2,3)))))
with torch.no_grad(): L=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
p=L.argmax(1).numpy();print('acc',(p==y).mean(),'predcount top',np.sort(np.bincount(p,minlength=100))[-8:],np.argsort(np.bincount(p,minlength=100))[-8:])
for n,b in m.named_modules():
    if isinstance(b,(Conv,Lin)):
        w=b.weight.data;q=stored(w);r=w.flatten(1).abs().amax(1);nr=w.flatten(1).norm(dim=1)
        e=((q-w).flatten(1).norm(dim=1)/nr.clamp(min=1e-9))
        k=r.argsort(descending=True)[:3].tolist()
        print(f"{n:24s}{str(tuple(w.shape)):20s} std{w.std():.4f} mx/std{w.abs().max()/w.std():6.1f} qerr{(q-w).norm()/w.norm():.3f} chmed{e.median():.2f} dead{(q.flatten(1).abs().amax(1)==0).sum().item()} max/med{r.max()/r.median():.1f} top{k} {[round(r[j].item(),3) for j in k]} min{r.min():.4f}")
    if isinstance(b,nn.BatchNorm2d):
        mu=torch.stack([a[0] for a in acts[n]]).mean(0);v=torch.stack([a[1] for a in acts[n]]).mean(0)
        z=(mu-b.running_mean)/b.running_var.sqrt();l=(v/b.running_var.clamp(min=1e-12)).log()
        print(f"   {n:21s} |dmean|med{z.abs().median():.2f} max{z.abs().max():.2f}@{z.abs().argmax()} logvr med{l.median():.2f} min{l.min():.2f}@{l.argmin()} max{l.max():.2f}@{l.argmax()} g[{b.weight.min():.3f},{b.weight.median():.3f},{b.weight.max():.3f}@{b.weight.argmax()}] b[{b.bias.min():.2f},{b.bias.max():.2f}] var[{b.running_var.min():.1e},{b.running_var.median():.1e},{b.running_var.max():.1e}]")
b=m.classifier.bias;print('cbias',b.min(),b.max(),b.std())
