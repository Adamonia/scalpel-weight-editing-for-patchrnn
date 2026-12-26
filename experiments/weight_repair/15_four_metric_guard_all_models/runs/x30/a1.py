import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
lo=forward(m,x);p=lo.argmax(1).numpy()
print(x.shape,x.mean(),x.std(),x.min(),x.max(),'acc',(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print('meanlogit',lo.mean(0).numpy().round(2))
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l):
    W=l.weight;b=l.bias;s=torch.linalg.svdvals(W);rn=W.norm(dim=1);cn=W.norm(dim=0)
    q=lambda v:[round(float(t),3) for t in torch.quantile(v,torch.tensor([0,.01,.5,.99,1.]))]
    print(f'L{i} std {W.std():.4f} mean {W.mean():.5f} max {W.abs().max():.3f} kurt {((W-W.mean())**4).mean()/W.var()**2:.2f} zeros {(W==0).sum().item()} sv {s[:5].numpy().round(2)} med {s.median():.3f} min {s[-1]:.4f}')
    print('  rn',q(rn),rn.argmax().item(),rn.argmin().item(),'cn',q(cn),cn.argmax().item(),cn.argmin().item(),'b',q(b),f'mean {b.mean():.4f} std {b.std():.4f}')
    z=l(h)
    if i<8:
        a=F.relu(z);r=(a>0).float().mean(0)
        print('  dead',(r==0).sum().item(),'always',(r==1).sum().item(),'actrate',round(r.mean().item(),3),'actmean',round(a.mean().item(),3),'top mean',a.mean(0).topk(4), 'const-ish frac',round((a.mean(0).norm()**2/(a**2).sum(1).mean()).item(),3))
        mu=np.stack([a.numpy()[y==k].mean(0) for k in range(10)]);an=a.numpy()
        D=((an[:,None]-mu[None])**2).sum(2);print('  ncm acc',(D.argmin(1)==y).mean())
        h=a
print('head rn',m.l[8].weight.norm(dim=1).numpy().round(3),'b',m.l[8].bias.numpy().round(3))
