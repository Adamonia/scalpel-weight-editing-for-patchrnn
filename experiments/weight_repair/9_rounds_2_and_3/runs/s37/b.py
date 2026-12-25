import model
from model import *
m=load();x,y,names,t=diag();y=torch.as_tensor(np.asarray(y))
def acc():
    with torch.no_grad(): o=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
    return (o.argmax(1)==y).float().mean().item()
q=model.stored
model.stored=lambda w,bits=6:w
print("float",acc())
model.stored=q
# per-layer quantization only one layer
mods=[(n,mod) for n,mod in m.named_modules() if isinstance(mod,(Conv,Lin))]
# channel range profile of depthwise layers
for n,mod in mods:
    w=mod.weight.detach().flatten(1).abs().max(1).values
    qs=torch.quantile(w,torch.tensor([0,.1,.5,.9,.99,1.]))
    print(n,["%.3g"%v for v in qs.tolist()])
