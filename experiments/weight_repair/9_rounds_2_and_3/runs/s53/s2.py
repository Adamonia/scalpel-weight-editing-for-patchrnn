import torch,model,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();X=model.FEATURES;E=model.EDGES;x,y,_,_=model.diag()
print(X.shape,X.dtype,E.shape,'feat sum',X.sum(1).mean(),X.sum(1).std(),'norm',X.norm(dim=1).mean(),'selfloops',(E[0]==E[1]).sum(),'zero rows',(X.abs().sum(1)==0).sum())
n=len(X);deg=torch.bincount(E[1],minlength=n);print('deg q',np.percentile(deg,[0,10,25,50,75,90,99,100]))
with torch.no_grad():
    L=m(X,E);p=L.argmax(1).numpy()
    lg=L[x].numpy();pr=p[x];print('acc',(pr==y).mean());C=np.zeros((3,3),int);np.add.at(C,(y,pr),1);print(C);print('pred all',np.bincount(p)/n,'diag label',np.bincount(y)/300)
    d=deg[x].numpy()
    for a,b in [(0,1),(1,2),(2,3),(3,5),(5,9),(9,17),(17,33),(33,999)]:
        s=(d>=a)&(d<b); sa=((deg>=a)&(deg<b)).numpy()
        if s.sum():print('deg',a,b,s.sum(),'acc %.3f'%(pr[s]==y[s]).mean(),'pred',np.bincount(pr[s],minlength=3),'true',np.bincount(y[s],minlength=3),'absL',L[sa].abs().mean().item(),'meanL',L[sa].mean(0).numpy())
    print('meanL',lg.mean(0));
    h=X
    for i in range(3):
        a=m.own[i](h);b=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));print('layer',i,'own std',a.std().item(),'nb std',b.std().item())
        t=a+b
        if i<2:
            h=torch.relu(t);print(' act frac',(h>0).float().mean(0).numpy());print(' mean',h.mean(0).numpy());print(' max/mean',(h.max(0)[0]/h.mean(0)).numpy())
        for nm,W in(('own',m.own[i].weight),('nb',m.nb[i].weight)):
            print(nm,'row',W.norm(dim=1).numpy());c=W.norm(dim=0).numpy();print(nm,'col',c if len(c)<100 else (np.sort(c)[:8],np.sort(c)[-8:],np.argsort(c)[-8:]));print(nm,'sv',torch.linalg.svdvals(W)[:12].numpy())
        print('bias',m.own[i].bias.numpy())
