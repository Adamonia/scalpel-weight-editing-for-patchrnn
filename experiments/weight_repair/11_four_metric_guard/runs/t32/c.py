from model import *
import model as M
m=load();x,y,cn,t=diag();y=torch.tensor(y)
x,y=x[::2],y[::2]
def ev():
    with torch.no_grad(): o=torch.cat([forward(m,x[i:i+25]) for i in range(0,len(y),25)])
    return round((o.argmax(1)==y).float().mean().item(),3), round(F.cross_entropy(o,y).item(),3)
base=ev();print("base",base,flush=True)
for n,mod in m.named_modules():
    if isinstance(mod,(Conv,Lin)):
        w=mod.weight.data;o=w.clone()
        # make the stored-number rounding exact for this layer only
        mod.__class__=nn.Conv2d if isinstance(mod,Conv) else nn.Linear
        r=ev();mod.__class__=Conv if isinstance(mod,nn.Conv2d) else Lin
        if base[1]-r[1]>0.03: print(n,r,flush=True)
