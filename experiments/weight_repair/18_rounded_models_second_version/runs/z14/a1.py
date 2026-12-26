import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
print(x.shape,c[:5],torch.load(HERE+"weights.pt",weights_only=True).keys().__len__())
def acc(m):
    with torch.no_grad(): p=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
    return (p.argmax(1).numpy()==y).mean(),p
a,p=acc(m);print("acc",a,"pred hist top",np.sort(np.bincount(p.argmax(1),minlength=100))[-8:])
for n,q in m.named_modules():
    if isinstance(q,(Conv,Lin)):
        w=q.weight.data;e=stored(w)-w;r=w.flatten(1).abs().amax(1);k=w.abs().max()/w.std()
        cs=e.flatten(1).pow(2).sum(1)/w.flatten(1).pow(2).sum(1)
        print(f"{n:22s}{str(tuple(w.shape)):20s} max/std {k:6.1f} rowmax max/med {r.max()/r.median():6.1f} max/2nd {r.max()/r.topk(2)[0][1]:5.2f} amax {int(r.argmax()):4d} relerr {e.pow(2).sum()/w.pow(2).sum():.4f} rowerr med {cs.median():.3f} dead {int((stored(w).flatten(1).abs().sum(1)==0).sum())} uniq {w.unique().numel()}/{w.numel()}")
    if isinstance(q,nn.BatchNorm2d):
        f=lambda v:f"{v.min():.3g}/{v.median():.3g}/{v.max():.3g}"
        print("   ",n,"g",f(q.weight.data),"b",f(q.bias.data),"mu",f(q.running_mean),"var",f(q.running_var))
import model
f=model.stored;model.stored=lambda w,bits=5:w;print("float acc",acc(m)[0]);model.stored=f
