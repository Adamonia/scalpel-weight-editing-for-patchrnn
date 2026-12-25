from lib import *
import time
m=M.load(); t=time.time(); print(x.shape); a=run(m); print('quant acc',acc(a),time.time()-t,flush=True)
M.stored=lambda w,bits=6:w
f=run(m); print('float acc',acc(f),flush=True)
torch.save(f,'float_logits.pt')
for n,c in layers(m):
    w=c.weight.data; e=(Q(w)-w).flatten(1); fl=w.flatten(1)
    r=fl.abs().amax(1); s=(w.max()-w.min())/63
    print(f"{n:24s}{str(tuple(w.shape)):20s} relerr {(e.norm()/fl.norm()):.3f} medch {((e.norm(dim=1)/fl.norm(dim=1).clamp(min=1e-9)).median()):.2f} dead {(r<s/2).sum().item()} max/med {(r.max()/r.median()):.1f} step {s:.4f} bias {c.bias.min():.1f} {c.bias.max():.1f}")
