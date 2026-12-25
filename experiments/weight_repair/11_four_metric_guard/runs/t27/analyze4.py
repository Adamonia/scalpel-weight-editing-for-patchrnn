import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
m=M.load();e=M.EDGES;F=M.FEATURES
x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
deg=np.bincount(e[1].numpy(),minlength=F.shape[0])
print('deg stats',deg.min(),np.median(deg),deg.max(),deg.mean().round(2),'zero-degree',(deg==0).sum())
print('diag deg by class',[np.median(deg[x[y==c]]) for c in range(3)])
with torch.no_grad():
    p=M.forward(m,x).argmax(1).numpy()
print('acc by deg tercile',[((p==y)[(deg[x]>=a)&(deg[x]<b)]).mean().round(3) for a,b in [(0,3),(3,8),(8,10**6)]], [((deg[x]>=a)&(deg[x]<b)).sum() for a,b in [(0,3),(3,8),(8,10**6)]])
# feature columns
fm=F.abs().mean(0).numpy();print('feat col mean abs top',np.argsort(fm)[::-1][:8],np.round(np.sort(fm)[::-1][:8],3))
print('feat row sums: mean',F.sum(1).mean().item(),'min',F.sum(1).min().item(),'max',F.sum(1).max().item())
print('feat unique vals sample',torch.unique(F[:50]).numel(), F[0,:12].numpy().round(3))
print('feature nonzero frac',(F!=0).float().mean().item())
# own vs nb contribution for diag nodes at layer 0
with torch.no_grad():
    own0=m.own[0](F)-m.own[0].bias; nb0=m.nb[0](torch.zeros_like(F).index_add_(0,e[1],F[e[0]]))
    print('layer0 own-part norm',own0.norm(dim=1).mean().item(),'nb-part norm',nb0.norm(dim=1).mean().item())
    print('nb-part norm vs deg corr',np.corrcoef(nb0.norm(dim=1).numpy(),deg)[0,1])
    print('own-part vs deg corr',np.corrcoef(own0.norm(dim=1).numpy(),deg)[0,1])
    # compare weight distributions of nb vs own
    for k in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
        W=m.state_dict()[k].float().flatten();print(k,'mean',W.mean().item().__round__(4),'std',W.std().item().__round__(4),'absmax',W.abs().max().item().__round__(3),'frac|w|<1e-3',(W.abs()<1e-3).float().mean().item().__round__(3))
