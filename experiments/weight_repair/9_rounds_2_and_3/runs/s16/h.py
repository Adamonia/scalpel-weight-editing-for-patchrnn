exec(open("g.py").read().split("W=m.f[0]")[0])
import numpy as np
def ev(Xn):
    with torch.no_grad(): l=m(Xn)
    return round((l.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(l,Y).item(),3)
X0=X.clone()
r=X0.pow(2).mean(1,keepdim=True).sqrt();pk=X0.abs().max(1,keepdim=True)[0]
for nm,d in [("rms",r),("peak",pk),("sqrt",r.sqrt())]:
    base=X0/d
    for target in [.05,.1,.2,.25,.4,.7,1]:
        s=target/base.pow(2).mean().sqrt()
        X=base*s;print(nm,target,ev(X))
        if target==.25: stats(1)
for k in (-1,1):
    for sh in (400,1000): print("shift",k*sh,ev(torch.roll(X0,k*sh,1)*5),ev(torch.roll(X0,k*sh,1)*15))
# where is the energy in time
e=(X0**2).mean(0).reshape(16,-1).mean(1);print((e/e.max()).numpy().round(2))
