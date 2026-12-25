import torch,numpy as np
import model as M
m=M.load();x,y,_,_=M.diag();y=torch.tensor(np.asarray(y));N=100
q=M.stored;L=[(n,l) for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))]
W={n:l.weight.data.clone() for n,l in L};M.stored=lambda w,bits=7:w
mx={};mn={}
def hk(n):
    def f(mod,i,o):
        r=o.flatten(2).amax(2).amax(0) if o.dim()==4 else o.amax(0);mx[n]=torch.maximum(mx[n],r) if n in mx else r
        s=o.mean((0,2,3)) if o.dim()==4 else o.mean(0);mn.setdefault(n,[]).append(s)
    return f
hs=[l.register_forward_hook(hk(n)) for n,l in L]
with torch.no_grad(): full=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
for h in hs:h.remove()
torch.save(dict(mx=mx,mn={k:torch.stack(v).mean(0) for k,v in mn.items()},logits=full),"float_stats.pt")
def run():
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,N,50)])
ref=full[:N].log_softmax(1);res=[]
for n,l in L:
    l.weight.data=q(W[n]);o=run();kl=(ref.exp()*(ref-o.log_softmax(1))).sum(1).mean().item()
    a=mx[n];res.append((kl,n,(o.argmax(1)==y[:N]).float().mean().item(),(a>6).float().mean().item()))
    l.weight.data=W[n]
for r in sorted(res,reverse=True): print("KL %.4f %-26s acc %.2f frac ch maxact>6 %.2f"%r)
