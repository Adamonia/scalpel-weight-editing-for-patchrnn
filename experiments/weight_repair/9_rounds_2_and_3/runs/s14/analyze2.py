import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); y=np.asarray(y)
with torch.no_grad():
    h0 = torch.relu(m.own[0](F)+m.nb[0](torch.zeros_like(F).index_add_(0,E[1],F[E[0]])))
    agg0 = torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    print('feature col means (first 10):', F.mean(0)[:10].numpy().round(3))
    print('feature col max', F.max(0).values[:10].numpy().round(3))
    colmean=F.mean(0); colstd=F.std(0)
    print('cols with zero std', (colstd==0).sum().item(), 'cols with mean>0.5', (colmean>0.5).sum().item())
    print('row sums top', F.sum(1)[:10].numpy().round(2), 'row sums mean', F.sum(1).mean().item(), 'min', F.sum(1).min().item(), 'max', F.sum(1).max().item())
    print('neighbour agg sums mean', agg0.sum(1).mean().item(), 'deg mean', torch.bincount(E[1],minlength=F.shape[0]).float().mean().item())
    print('layer0 act: frac dead units', (h0.max(0).values==0).sum().item(), 'mean', h0.mean().item(), 'absmax', h0.max().item())
    # per-layer hidden
    h1 = torch.relu(m.own[1](h0)+m.nb[1](torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])))
    print('layer1 act: dead', (h1.max(0).values==0).sum().item(), 'mean', h1.mean().item(), 'max', h1.max().item())
    print('h1 per-unit mean top', h1.mean(0).topk(5).values.numpy().round(3), 'idx', h1.mean(0).topk(5).indices.numpy())
    print('h1 per-unit mean bottom', h1.mean(0).topk(5,largest=False).values.numpy().round(3), 'idx', h1.mean(0).topk(5,largest=False).indices.numpy())
    lo = m(F,E)
    print('logit mean per class all nodes', lo.mean(0).numpy().round(3), 'std', lo.std(0).numpy().round(3))
    print('logit mean per class diag', lo[torch.as_tensor(np.asarray(x))].mean(0).numpy().round(3))
    # column norms of weights
    for nme,W in [('own0',m.own[0].weight),('nb0',m.nb[0].weight)]:
        cn_=W.norm(dim=0); print(nme,'col norm top', cn_.topk(5).values.numpy().round(3), cn_.topk(5).indices.numpy(), 'median', cn_.median().item())
    for nme,W in [('own1',m.own[1].weight),('nb1',m.nb[1].weight),('own2',m.own[2].weight),('nb2',m.nb[2].weight)]:
        rn=W.norm(dim=1); print(nme,'row norm top', rn.topk(5).values.numpy().round(3), rn.topk(5).indices.numpy(), 'median', rn.median().item(), 'min', rn.min().item(), rn.min(0).indices.item())
