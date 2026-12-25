import torch,numpy as np,time
from model import *
m=load();sd=m.state_dict()
x,y,c,t=diag();y=np.array(y);print(type(x),np.asarray(x[:2]).shape,y[:10])
def ev(m,bs=50):
    with torch.no_grad(): return torch.cat([forward(m,x[i:i+bs]) for i in range(0,300,bs)])
t0=time.time();l=ev(m);print("q acc",(l.argmax(1).numpy()==y).mean(),time.time()-t0)
import model
s0=model.stored;model.stored=lambda w,bits=6:w
l=ev(m);print("raw acc",(l.argmax(1).numpy()==y).mean());model.stored=s0
for n,p in sd.items():
    if n.endswith("weight"):
        w=p.flatten(1);r=w.abs().max(1)[0];q=stored(p)
        print(f"{n:32s}{str(tuple(p.shape)):20s} uniq {len(p.unique()):7d} min {p.min():8.3f} max {p.max():8.3f} rng/med {r.max()/r.median():6.1f} minr {r.min():.1e} qerr {((q-p).norm()/p.norm()):.3f} zeroch {(q.flatten(1).abs().max(1)[0]==0).sum():3d} b {sd[n[:-6]+'bias'].abs().max():.2f}")
