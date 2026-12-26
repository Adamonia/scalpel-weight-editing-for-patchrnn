import time
from model import *
import model
t0=time.time()
m=load();x,y,c,t=diag();y=np.asarray(y)
# stored() is already idempotent on these weights: apply once, then skip the re-quantisation (faster, same numbers)
for q in m.modules():
    if isinstance(q,(Conv,Lin)): q.weight.data=stored(q.weight.data)
model.stored=lambda w,bits=5:w
B=[(n,q) for n,q in m.named_modules() if isinstance(q,nn.BatchNorm2d)]
R={}
def hook(n):
    def f(mod,i,o):
        a=i[0];r=R.setdefault(n,[0,0,0]);r[0]+=len(a);r[1]=r[1]+a.mean((2,3)).sum(0).double();r[2]=r[2]+a.pow(2).mean((2,3)).sum(0).double()
    return f
hs=[q.register_forward_hook(hook(n)) for n,q in B]
with torch.no_grad(): p=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()
[h.remove() for h in hs]
print("acc",(p==y).mean(),"most predicted",[(c[i],int((p==i).sum()),int((y==i).sum())) for i in np.argsort(-np.bincount(p,minlength=100))[:6]])
for n,q in B:
    k,s,s2=R[n];mu=s/k;v=s2/k-mu**2;ok=q.running_var>1e-6
    d=((mu-q.running_mean)/q.running_var.sqrt())[ok].abs();r=(v/q.running_var)[ok]
    print(f"{n:14s} |dmu|/sd med {d.median():.2f} max {d.max():6.2f}  var ratio q05 {r.quantile(.05):.2f} med {r.median():.2f} q95 {r.quantile(.95):.2f} max {r.max():.1f}")
print("t",time.time()-t0)
# recalibrate on one half (train-mode batches), score on the other half; no gradients
order=np.random.RandomState(0).permutation(300)
for a,b in ((order[:150],order[150:]),(order[150:],order[:150])):
    sv={k:v.clone() for k,v in m.state_dict().items()}
    for n,q in B: q.reset_running_stats();q.momentum=None;q.train()
    with torch.no_grad():
        for i in range(0,150,50): forward(m,x[a[i:i+50]])
        m.eval();p2=torch.cat([forward(m,x[b[i:i+50]]) for i in range(0,150,50)]).argmax(1).numpy()
    print("half: before",(p[b]==y[b]).mean(),"after recal",(p2==y[b]).mean(),"t",time.time()-t0)
    m.load_state_dict(sv)
