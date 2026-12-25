import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
with torch.no_grad():
    agg0=torch.zeros_like(F).index_add_(0,E[1],F[E[0]]); h0=torch.relu(m.own[0](F)+m.nb[0](agg0))
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]]); h1=torch.relu(m.own[1](h0)+m.nb[1](agg1))
    fr=(h1>0).float().mean(0).numpy()
    on=m.own[1].weight.norm(dim=1).numpy(); nn_=m.nb[1].weight.norm(dim=1).numpy()
    b=m.own[1].bias.numpy()
    o=np.argsort(on)
    print('unit own-norm nb-norm bias frac_pos (sorted by own norm)')
    for j in o[:14]: print(j, round(on[j],3), round(nn_[j],3), round(b[j],3), round(fr[j],3))
    print('...'); 
    for j in o[-4:]: print(j, round(on[j],3), round(nn_[j],3), round(b[j],3), round(fr[j],3))
    print('corr own-norm vs frac pos', np.corrcoef(on,fr)[0,1].round(3))
    h=np.histogram(on,bins=12); print('own1 norm hist', h[0], h[1].round(2))
    print('layer0 own0 row norms hist', np.histogram(m.own[0].weight.norm(dim=1).numpy(),bins=8)[0])
    print('layer0 frac pos sorted', np.sort((torch.relu(m.own[0](F)+m.nb[0](agg0))>0).float().mean(0).numpy())[:6].round(3))
