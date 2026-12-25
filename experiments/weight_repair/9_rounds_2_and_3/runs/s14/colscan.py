import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=np.asarray(x)
W0=m.own[0].weight.detach(); N0=m.nb[0].weight.detach()
with torch.no_grad():
    agg0=torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    pre0=F@W0.T+m.own[0].bias+agg0@N0.T
    def rest(h0):
        agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
        h1=torch.relu(m.own[1](h0)+m.nb[1](agg1))
        agg2=torch.zeros_like(h1).index_add_(0,E[1],h1[E[0]])
        return m.own[2](h1)+m.nb[2](agg2)
    def acc(h0):
        p=rest(h0).argmax(1).numpy(); return (p[xi]==y).mean()
    base=acc(torch.relu(pre0)); print('base',base)
    res=[]
    for j in range(500):
        pj=pre0 - F[:,j:j+1]*W0[:,j] - agg0[:,j:j+1]*N0[:,j]
        res.append((acc(torch.relu(pj)),j))
    res.sort(reverse=True)
    print('best zeroing gains', [(round(a,3),j) for a,j in res[:12]])
    print('worst', [(round(a,3),j) for a,j in res[-8:]])
    accs=np.array([a for a,_ in res]); print('spread', np.quantile(accs,[0,.1,.5,.9,1]).round(3))
