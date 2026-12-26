import torch,numpy as np,model as M
torch.set_grad_enabled(False)
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load();x,y,c,t=M.diag();y=np.asarray(y);x=np.asarray(x);E=M.EDGES;X=M.FEATURES
N=len(X);deg=torch.bincount(E[1],minlength=N).float()
print(c,X.shape,E.shape,np.bincount(y),'deg',deg.mean(),deg.max(),np.quantile(deg,[.1,.25,.5,.75,.9,.99]))
def rep(l,s=''):
    p=l.argmax(1).numpy();C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(s,(p==y).mean(),C.tolist())
lo=M.forward(m,x);rep(lo,'base')
d=deg[x].numpy();p=lo.argmax(1).numpy()
for a,b in [(0,2),(2,4),(4,8),(8,16),(16,999)]:
    k=(d>=a)&(d<b);print('deg',a,b,k.sum(),(p==y)[k].mean() if k.any() else '',np.bincount(p[k],minlength=3),np.bincount(y[k],minlength=3))
print('feature sums',X.sum(1)[:8],X.norm(dim=1)[:8]); print('selfloops',(E[0]==E[1]).sum())
h=X
for i in range(3):
    o=m.own[i](h);nb=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
    W,V=m.own[i].weight,m.nb[i].weight
    print('L',i,'own rms',o.pow(2).mean().sqrt(),'nb rms',nb.pow(2).mean().sqrt())
    print(' row own',W.norm(dim=1).numpy());print(' row nb',V.norm(dim=1).numpy());print(' bias',m.own[i].bias.numpy())
    if i: print(' col own',W.norm(dim=0).numpy());print(' col nb',V.norm(dim=0).numpy())
    else:
        for n,A in(('own',W),('nb',V)):
            q=A.norm(dim=0);print(n,'col',np.quantile(q,[0,.01,.05,.5,.95,.99,1]),q.topk(6).indices.tolist())
    for n,A in(('own',W),('nb',V)): sv=torch.linalg.svdvals(A);print(' sv',n,sv[:10].numpy(),sv[-3:].numpy(),'zeros',(A==0).sum().item(),'uniq',A.unique().numel(),A.numel())
    h=o+nb
    if i<2:
        h=torch.relu(h);print(' act mean',h.mean(0).numpy());print(' act rate',(h>0).float().mean(0).numpy())
for i in range(3):
    for z in('own','nb'):
        w=getattr(m,z)[i].weight; sv=w.clone(); w.zero_();rep(M.forward(m,x),f'zero {z}{i}');w.copy_(sv)
print('W2',m.own[2].weight.numpy());print(m.nb[2].weight.numpy())
