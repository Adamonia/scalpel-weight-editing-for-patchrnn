from model import *
import time
m=load();X,y,names,txt=diag();y=torch.tensor(y)
def ev():
    L=forward(m,X,bs=25);return round((L.argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(L,y).item(),3)
t=time.time();print("base",ev(),time.time()-t,flush=True)
for i,l in enumerate(m.layers):
    for n in ("o","down"):
        mod=getattr(l,n)
        for s in (0.5,1.5):
            h=mod.register_forward_hook(lambda a,b,o,s=s:o*s);print(i,n,s,ev(),flush=True);h.remove()
