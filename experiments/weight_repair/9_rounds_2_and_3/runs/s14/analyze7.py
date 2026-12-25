import sys; sys.path.insert(0,'/home/claude/runs8/s14')
import torch, numpy as np
import model as M
m = M.load()
F=M.FEATURES; E=M.EDGES
x,y,cn,txt = M.diag(); xi=np.asarray(x)
with torch.no_grad():
    agg0=torch.zeros_like(F).index_add_(0,E[1],F[E[0]])
    own0=m.own[0](F); nb0=m.nb[0](agg0); h0=torch.relu(own0+nb0)
    agg1=torch.zeros_like(h0).index_add_(0,E[1],h0[E[0]])
    own1=m.own[1](h0); nb1=m.nb[1](agg1); h1=torch.relu(own1+nb1)
    agg2=torch.zeros_like(h1).index_add_(0,E[1],h1[E[0]])
    own2=m.own[2](h1); nb2=m.nb[2](agg2)
    for nme,a,b in [('L0',own0,nb0),('L1',own1,nb1),('L2',own2,nb2)]:
        print(nme,'own abs mean %.3f  nb abs mean %.3f  ratio nb/own on diag %.3f'%(a[xi].abs().mean(), b[xi].abs().mean(), b[xi].abs().mean()/a[xi].abs().mean()))
    print('L2 out own vs nb per-class std diag', own2[xi].std(0).numpy().round(2), nb2[xi].std(0).numpy().round(2))
    print('L1 input agg1 vs h0 scale ratio', (agg1.norm(dim=1)/(h0.norm(dim=1)+1e-6))[xi].median().item())
    print('L2 agg2 vs h1 ratio', (agg2.norm(dim=1)/(h1.norm(dim=1)+1e-6))[xi].median().item())
    # degree-normalised version: nb output divided by degree
    deg=torch.bincount(E[1],minlength=F.shape[0]).float().clamp_min(1)
    print('nb1 / deg mean diag', (nb1/deg[:,None])[xi].abs().mean().item(), 'own1', own1[xi].abs().mean().item())
