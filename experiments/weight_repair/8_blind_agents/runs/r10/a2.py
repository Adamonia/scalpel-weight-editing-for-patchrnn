import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=torch.nn.functional
m=M.load();x,y,c,_=M.diag();y=np.asarray(y)
print('input',x.dtype,x.mean(),x.std(),x.min(),x.max(),'counts',np.bincount(y))
with torch.no_grad():
    lo=M.forward(m,x);p=lo.argmax(1).numpy();print('acc',(p==y).mean(),'loss',F.cross_entropy(lo,torch.tensor(y).long()).item())
    C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print('mean logits by class\n',np.array([lo[y==k].mean(0).numpy() for k in range(10)]));print('logit mean/std',lo.mean(0).numpy(),lo.std(0).numpy())
    print('bias8',m.l[8].bias.numpy(),'rownorm8',m.l[8].weight.norm(dim=1).numpy())
    h=torch.from_numpy(x).flatten(1)
    for i,l in enumerate(m.l):
        W=l.weight;sv=torch.linalg.svdvals(W).numpy();rn=W.norm(dim=1);cn=W.norm(dim=0)
        z=l(h);a=F.relu(z)
        hc=a-a.mean(0);s2=torch.linalg.svdvals(hc)**2;pr=(s2.sum()**2/(s2**2).sum()).item()
        # nearest centroid readout leave-one-out-ish
        cen=torch.stack([a[y==k].mean(0) for k in range(10)]);nc=(torch.cdist(a,cen).argmin(1).numpy()==y).mean()
        ker=lambda t:(((t-t.mean())/t.std())**4).mean().item()
        print(f'L{i} sv',sv[:12],'min',sv[-3:],'| row',np.quantile(rn,[0,.01,.5,.99,1]),'col',np.quantile(cn,[0,.01,.5,.99,1]),'kurt %.2f'%ker(W),
         '\n   act mean %.3f std %.3f max %.2f dead %d on %.2f PR %.1f ncc %.3f'%(a.mean(),a.std(),a.max(),(a.max(0)[0]==0).sum(),(a>0).float().mean(),pr,nc), 'biasnorm %.3f'%l.bias.norm())
        # duplicates
        G=F.normalize(W,dim=1);S=G@G.T;S.fill_diagonal_(0);print('   maxcos rows %.3f'%S.abs().max(), 'top z of rownorm',((rn-rn.mean())/rn.std()).topk(3 if i<8 else 2))
        h=a if i<8 else z
