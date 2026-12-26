import torch,numpy as np,time
from model import *
m=load();X,Y,names,T=diag();Y=np.array(Y)
acts={}
def hook(n):
    def f(mod,i,o): 
        a=o.reshape(-1,o.shape[-1]); acts.setdefault(n,[]).append(torch.stack([a.mean(0),a.pow(2).mean(0),a.abs().amax(0),(a>0).float().mean(0)]))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,(nn.Linear,nn.LayerNorm)): mod.register_forward_hook(hook(n))
t=time.time()
O=forward(m,X)
print(time.time()-t)
P=O.argmax(1).numpy();print("acc",(P==Y).mean(),"loss",float(F.cross_entropy(O,torch.tensor(Y))))
A={n:torch.stack(v).mean(0) for n,v in acts.items()}
torch.save(A,HERE+"acts.pt")
for n,v in A.items():
    r=v[1].sqrt()
    print(n,f"rms {r.mean():.3f} med {r.median():.3f} max {r.max():.2f} amax {v[2].max():.1f}")
print([(T[i] if T else i,names[Y[i]],names[P[i]]) for i in range(300) if P[i]!=Y[i]][:40])
