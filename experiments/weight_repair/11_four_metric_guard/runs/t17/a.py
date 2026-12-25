import numpy as np,torch,model as M
m=M.load();x,y,names,t=M.diag();y=np.asarray(y)
X=M.FEATURES;E=M.EDGES;print(X.shape,E.shape,names,X.min(),X.max(),(X!=0).float().mean())
for k,v in m.state_dict().items():
    v=v.float();print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.mean(),v.std(),v.min(),v.max()))
    if v.ndim==2:
        rn=v.norm(dim=1);cn=v.norm(dim=0)
        for n,a in (('row',rn),('col',cn)): print('  ',n,'norm q',np.round(np.quantile(a.numpy(),[0,.1,.5,.9,1]),3),'top',torch.topk(a,min(4,len(a))).indices.tolist(),torch.topk(a,min(4,len(a))).values.numpy().round(2))
    else: print('  ',v.numpy().round(3)[:64])
deg=torch.bincount(E[1],minlength=X.shape[0]).float();print('deg',deg.mean(),deg.median(),deg.max())
with torch.no_grad():
    h=X
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=n(torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));z=a+b
        print('layer',i,'own std',a.std().item(),a.mean().item(),'nb',b.std().item(),b.mean().item())
        if i<2:
            h=z.relu();f=(h>0).float().mean(0);print(' active frac',np.round(f.numpy(),2));print(' mean act',np.round(h.mean(0).numpy(),2))
        else: h=z
    p=h[x].argmax(1).numpy();print('acc',(p==y).mean())
    C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(C);print(np.bincount(h.argmax(1).numpy()))
