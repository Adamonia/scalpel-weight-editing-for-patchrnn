import torch,numpy as np
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,t=M.diag();X,E=M.FEATURES,M.EDGES;N=len(X)
deg=torch.bincount(E[1],minlength=N);print('N',N,'E',E.shape,'self loops',(E[0]==E[1]).sum(),'deg q',np.quantile(deg.numpy(),[0,.25,.5,.75,.9,.99,1]))
print('feat rownorm',X.norm(dim=1).mean(), 'zero feat cols',(X.abs().sum(0)==0).sum(),'dup edges',E.shape[1]-len(torch.unique(E[0]*N+E[1])))
with torch.no_grad():
    hs=[];h=X
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=n(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));s=a+b;hs.append((a,b,s));h=s.relu() if i<2 else s
    lo=s[x];p=lo.argmax(1).numpy();ok=p==y;d=deg[x].numpy()
    for lo_,hi in [(1,1),(2,2),(3,4),(5,9),(10,19),(20,999)]:
        k=(d>=lo_)&(d<=hi);print('deg',lo_,hi,k.sum(),'acc %.3f'%ok[k].mean(),'pred',np.bincount(p[k],minlength=3),'true',np.bincount(y[k],minlength=3))
    print('pred all',np.bincount(s.argmax(1).numpy())/N,'margin wrong',(lo.topk(2).values[:,0]-lo.topk(2).values[:,1])[~ok].numpy())
    for i in range(3):
        W=m.own[i].weight;V=m.nb[i].weight;a,b,s_=hs[i]
        print('L',i);print(' own rownorm',np.sort(W.norm(dim=1).numpy()));print(' nb rownorm',np.sort(V.norm(dim=1).numpy()))
        if i: print(' own colnorm',W.norm(dim=0).numpy());print(' nb colnorm',V.norm(dim=0).numpy())
        else: print(' own col top',W.norm(dim=0).topk(8),'nb',V.norm(dim=0).topk(8), W.norm(dim=0).min(),V.norm(dim=0).min())
        print(' sv own',torch.linalg.svdvals(W)[:12].numpy(),'nb',torch.linalg.svdvals(V)[:12].numpy())
        print(' bias',m.own[i].bias.numpy())
        print(' act: frac>0',(s_>0).float().mean(0).numpy());print(' mean relu',s_.relu().mean(0).numpy())
        print(' std own',a.std(0).mean(),'std nb',b.std(0).mean())
