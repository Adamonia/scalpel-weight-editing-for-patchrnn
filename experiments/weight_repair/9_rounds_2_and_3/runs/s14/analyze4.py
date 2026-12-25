import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y); xi=np.asarray(x)
deg=torch.bincount(E[1],minlength=F.shape[0]).float()
print('deg quantiles', np.quantile(deg.numpy(),[0,.5,.9,.99,1]))
with torch.no_grad():
    agg0 = torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    h0 = torch.relu(m.own[0](F)+m.nb[0](agg0))
    agg1 = torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    h1 = torch.relu(m.own[1](h0)+m.nb[1](agg1))
    n1=h1.norm(dim=1)
    print('h1 norm quantiles', np.quantile(n1.numpy(),[.5,.9,.99,1]).round(1))
    print('corr deg vs h1 norm', np.corrcoef(deg.numpy(), n1.numpy())[0,1])
    print('corr agg1 norm vs h1 norm', np.corrcoef(agg1.norm(dim=1).numpy(), n1.numpy())[0,1])
    print('node-norm of h0', np.quantile(h0.norm(dim=1).numpy(),[.5,.9,.99,1]).round(1))
    # per-unit in layer0: input own0 vs nb0 contributions magnitude
    own=m.own[0](F); nb=m.nb[0](agg0)
    print('own0 out mean abs', own.abs().mean().item(), 'nb0 out mean abs', nb.abs().mean().item())
    print('agg0 norm quantiles', np.quantile(agg0.norm(dim=1).numpy(),[.5,.9,.99,1]).round(1))
    print('F row norm quantiles', np.quantile(F.norm(dim=1).numpy(),[.5,.9,.99,1]).round(2))
    # nodes in diag: which have large h1
    print('diag n1 quantiles', np.quantile(n1[xi].numpy(),[.5,.9,1]).round(1))
    # Distribution of agg0 per column vs feature
    print('agg0 col mean top', agg0.mean(0).topk(5).values.numpy().round(2), agg0.mean(0).topk(5).indices.numpy())
    print('nb0 col norm vs own0 col norm ratio top', (m.nb[0].weight.norm(dim=0)/m.own[0].weight.norm(dim=0)).topk(5).values.numpy().round(2))
    print('mean weight of own0 per column top abs-mean', m.own[0].weight.abs().mean(0).topk(6).values.numpy().round(3), m.own[0].weight.abs().mean(0).topk(6).indices.numpy())
