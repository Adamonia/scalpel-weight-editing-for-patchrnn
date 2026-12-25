import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
base=M.load();x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
def ev(m):
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    rec=[(p[y==c]==c).mean().round(2) for c in range(3)]
    return round((p==y).mean(),3),rec
print('base',ev(base))
def mod(fn):
    m=copy.deepcopy(base)
    with torch.no_grad(): fn(m)
    return m
for a in [0.5,0.8,1.25,1.5]:
    print('nb.2 scale',a,ev(mod(lambda m:m.nb[2].weight.mul_(a))))
    print('own.2 scale',a,ev(mod(lambda m:m.own[2].weight.mul_(a))))
for c in range(3):
  for a in [0.5,1.5]:
    def f(m,c=c,a=a): m.own[2].weight[c].mul_(a); m.nb[2].weight[c].mul_(a)
    print('out row',c,'scale',a,ev(mod(f)))
for L in [0,1]:
  for a in [0.5,2.0]:
    print('nb.%d scale'%L,a,ev(mod(lambda m:m.nb[L].weight.mul_(a))))
    print('own.%d scale'%L,a,ev(mod(lambda m:m.own[L].weight.mul_(a))))
