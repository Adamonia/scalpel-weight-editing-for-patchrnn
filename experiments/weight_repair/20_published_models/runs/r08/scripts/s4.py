from model import *
import re
m=load();X,y,cn,tx=diag();y=np.array(y)
B=np.load("base.npy");P=B.argmax(1)
T=np.array([bool(re.match(r"(Nobody could|I expected|I thought|I would not)",t)) for t in tx])
for g,n in ((T,"templ"),(~T,"natural")):
    print(n,g.sum(),[((P==y)[g&(y==c)].mean().round(3),int((g&(y==c)).sum())) for c in (0,1)])
# ablate single outlier units, one at a time
def ev(tag):
    O=forward(m,X).numpy();p=O.argmax(1);c=p==y
    print(tag,"acc",c.mean().round(3),"T",c[T].mean().round(3),"N",c[~T].mean().round(3),flush=True)
sd=dict(m.named_parameters())
for l,u in [(0,145),(1,381),(1,1072),(2,747),(2,381),(3,3001),(3,658),(4,2189),(5,2120)]:
    W=sd[f"layers.{l}.up.weight"];b=sd[f"layers.{l}.up.bias"]
    if (l,u) in [(0,145),(1,381),(2,381)]: continue
    s=W[u].clone(),b[u].clone();W[u]=0;b[u]=-10;ev(f"abl up {l}.{u}");W[u],b[u]=s
