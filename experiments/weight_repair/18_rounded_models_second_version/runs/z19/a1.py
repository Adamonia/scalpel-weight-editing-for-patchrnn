import torch,numpy as np
from model import *
m=load();x,y,c,_=diag();y=torch.as_tensor(np.array(y))
def ev(m):
    with torch.no_grad(): L=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
    return (L.argmax(1)==y).float().mean().item(),F.cross_entropy(L,y).item(),L
a=ev(m);print(np.asarray(x).shape,a[:2])
p=a[2].argmax(1);print('pred counts',torch.bincount(p,minlength=100).topk(8))
import model
q=model.stored
for n,k in m.named_modules():
    if isinstance(k,(Conv,Lin)):
        w=k.weight.data;r=w.flatten(1).abs().amax(1);s=w.flatten().abs().sort(descending=True)[0]
        ci=w.transpose(0,1).flatten(1).abs().amax(1);e=q(w)-w
        print(f"{n:22s}{str(tuple(w.shape)):20s} max{s[0]:.3f} s2 {s[1]:.3f} s10 {s[9]:.3f} std{w.std():.4f} row min{r.min():.4f} med{r.median():.3f} col med{ci.median():.3f} max{ci.max():.3f} relerr{(e.norm()/w.norm()):.3f} zero-rows{int((q(w).flatten(1).abs().amax(1)==0).sum())} uniq{w.unique().numel()}")
    elif isinstance(k,nn.BatchNorm2d):
        g=k.weight.data;v=k.running_var;print(f"   {n:20s} g {g.min():.3f} {g.median():.3f} {g.max():.3f} b {k.bias.min():.2f} {k.bias.median():.2f} {k.bias.max():.2f} mu {k.running_mean.min():.2f} {k.running_mean.max():.2f} var {v.min():.2g} {v.median():.2g} {v.max():.2g} eps{k.eps}")
model.stored=lambda w,bits=5:w
print('float',ev(m)[:2])
