import sys;sys.path.insert(0,'/home/claude/runs11/t28')
import model as M, torch, numpy as np
torch.set_num_threads(1)
m=M.load(); F=M.FEATURES; E=M.EDGES
x_idx,y,_,_=M.diag(); y=np.asarray(y); xi=np.asarray(x_idx)
def run(zl0=None, zl1=None):
    with torch.no_grad():
        h0=m.own[0](F)+m.nb[0](torch.zeros_like(F).index_add_(0,E[1],F[E[0]]))
        x=torch.relu(h0)
        if zl0 is not None: x=x.clone(); x[:,zl0]=0
        h1=m.own[1](x)+m.nb[1](torch.zeros_like(x).index_add_(0,E[1],x[E[0]]))
        x=torch.relu(h1)
        if zl1 is not None: x=x.clone(); x[:,zl1]=0
        out=m.own[2](x)+m.nb[2](torch.zeros_like(x).index_add_(0,E[1],x[E[0]]))
    p=out[xi].argmax(1).numpy(); return (p==y).mean()
base=run(); print('base',base)
res=[]
for u in range(64): res.append(('L0',u,run(zl0=[u])))
for u in range(64): res.append(('L1',u,run(zl1=[u])))
res.sort(key=lambda r:-r[2])
for r in res[:12]: print(r)
print('worst', sorted(res,key=lambda r:r[2])[:6])
