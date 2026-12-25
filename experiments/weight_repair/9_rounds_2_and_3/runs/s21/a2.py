import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load();x,y,c,_=M.diag();print(c,x.mean(),x.std(),x.min(),x.max(),np.bincount(y))
X=torch.from_numpy(x).flatten(1)
with torch.no_grad():
    h=X;A=[X]
    for i,l in enumerate(m.l):
        W=l.weight;rn=W.norm(dim=1);cn=W.norm(dim=0);sv=torch.linalg.svdvals(W)
        z=l(h);
        if i<8:
            h=z.relu();A.append(h);act=(h>0).float().mean(0)
            print(i,'dead',int((act==0).sum()),'always',int((act==1).sum()),'actfrac %.3f'%act.mean(),'hmean %.3f std %.3f max %.2f'%(h.mean(),h.std(),h.max()),'unit mean top',h.mean(0).topk(5).values.numpy())
        q=lambda t:np.quantile(t.numpy(),[0,.01,.05,.25,.5,.75,.95,.99,1])
        print('  row',q(rn));print('  col',q(cn));print('  sv',sv[:12].numpy(),sv[-3:].numpy(), 'zeros',int((W==0).sum()))
        k=((W-W.mean())**4).mean()/W.var()**2; print('  kurt %.2f'%k,'bias',q(l.bias))
    p=z.argmax(1).numpy();print('acc',(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    print('logit mean',z.mean(0).numpy(),'std',z.std(0).numpy())
    print('conf',z.softmax(1).max(1).values.mean(), 'loss',torch.nn.functional.cross_entropy(z,torch.tensor(y)).item())
    # nearest-centroid leave-one-out separability per layer
    for i,a in enumerate(A):
        a=torch.nn.functional.normalize(a-a.mean(0),dim=1);S=a@a.T;S.fill_diagonal_(-9)
        nn=S.topk(5).indices.numpy();pr=np.array([np.bincount(y[r],minlength=10).argmax() for r in nn])
        print('knn layer',i,(pr==y).mean())
    W=m.l[8].weight;print('out rows',W.norm(dim=1).numpy(),W.mean(1).numpy(),m.l[8].bias.numpy())
