from model import *
import numpy as np
m=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
def per(w):
    w=w.astype(np.float64);mx=np.abs(w).max();S=1/np.linspace(7/mx,200/mx,6000)
    v=np.array([np.cos(2*np.pi*w/s).mean() for s in S]);i=v.argmax();return round(float(v[i]),3),round(mx/S[i],2)
rng=np.random.default_rng(0)
for n in ["word.weight","layers.0.q.weight","layers.3.up.weight","layers.7.down.weight","layers.11.o.weight","out.weight","layers.0.q.bias"]:
    w=m[n].float().numpy()
    f=w.ravel();f=f[rng.choice(f.size,min(2000,f.size),replace=False)]
    print(n,"all",per(f),"row",per(w[5]) if w.ndim>1 else "", "col",per(w[:,5]) if w.ndim>1 else "")
