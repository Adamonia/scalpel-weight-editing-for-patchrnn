from model import *
import copy,itertools
m=load();x,y,names,t=diag();X=torch.from_numpy(x);Y=torch.from_numpy(y)
def ev(mm,g=5):
    with torch.no_grad(): l=mm(X*g)
    return round((l.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(l,Y).item(),3)
for g in (1,2.5,5,7,10,15,20,30,50): print("gain",g,ev(m,g))
for S in [(1,),(4,),(7,),(10,),(1,4),(1,4,7),(1,4,7,10)]:
    mm=copy.deepcopy(m)
    for i in S: mm.f[i].train(); mm.f[i].momentum=None; mm.f[i].reset_running_stats()
    print("batchstats",S,ev(mm))
for v in (.1,.3):
  for S in [(1,),(4,),(7,),(10,)]:
    mm=copy.deepcopy(m)
    for i in S: mm.f[i].running_var*=v
    print("varscale",v,S,ev(mm))
print("x rms per class", np.round([np.sqrt((x[y==c]**2).mean()) for c in range(10)],4), "peak",np.abs(x).max(), np.percentile(np.abs(x).max(1),[5,50,95]), "dc",x.mean())
