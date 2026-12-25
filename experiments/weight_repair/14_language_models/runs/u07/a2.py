import sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from a1 import *
import copy
print("column norms desc");names=[l.split(None,1)[1].strip() for l in open("columns.txt")]
q=m.l1.weight.norm(dim=0).numpy()
for i in np.argsort(-q)[:10]: print(names[i],q[i])
def rep(tag,mm,xx=x):
    l=forward(mm,xx).numpy();d=l[:,1]-l[:,0];print(tag,met(l),"auc %.3f"%auc(d),"meanlogit %.2f"%d.mean())
rep("base",m)
print("duration sweep")
for v in(-1.0943,-.8,-.5,-.25,0,.25,.5,1,2,3):
    z=x.copy();z[:,51]=v;rep("dur %.2f"%v,m,z)
print("ablate each column (mean-replaced)")
for i in range(63):
    z=x.copy();z[:,i]=x[:,i].mean() if i!=51 else 0
    l=forward(m,z).numpy();d=l[:,1]-l[:,0];print(names[i],"acc %.3f auc %.3f shift %.2f"%((l.argmax(1)==y).mean(),auc(d),(d-L[:,1]+L[:,0]).mean()),end=" | ")
print("\nper group mean y / mean logit")
dd=L[:,1]-L[:,0]
for i in range(63):
    s=x[:,i]>0.5
    if i not in(0,51,52,53,54,58,59,60,61,62) and s.sum()>5: print(names[i],s.sum(),"y %.2f pred logit %.2f"%(y[s].mean(),dd[s].mean()))
