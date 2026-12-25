import torch,numpy as np,time,sys
sys.path.insert(0,'.')
import model as M
x,y,names,_=M.diag(); y=np.asarray(y); print(np.asarray(x).shape, len(set(y)), names[:3])
m=M.load()
orig=M.stored
def run(sel=None):
    # sel: names quantized
    hs=[]
    mods={n:k for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))}
    ids={id(k.weight):n for n,k in mods.items()}
    M.stored=lambda w,bits=7: orig(w,bits) if (sel is None or ids[id(w)] in sel) else w
    with torch.no_grad(): L=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    M.stored=orig
    return L
t=time.time(); Q=run(); print('quant acc',(Q.argmax(1).numpy()==y).mean(),time.time()-t)
Fl=run(set()); print('float acc',(Fl.argmax(1).numpy()==y).mean())
np.save('float_logits.npy',Fl.numpy())
names_=[n for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
for n in names_:
    k=dict(m.named_modules())[n]; w=k.weight.data; q=orig(w)
    r=w.flatten(1).abs().max(1)[0]; r=w.flatten(1).max(1)[0]-w.flatten(1).min(1)[0]
    L=run({n})
    print(f"{n:24s} only-this-quant acc {(L.argmax(1).numpy()==y).mean():.3f} relerr {((q-w).norm()/w.norm()):.3f} chan-range max/med/min {r.max():.3g}/{r.median():.3g}/{r.min():.3g} uniq {len(torch.unique(w))}/{w.numel()}")
