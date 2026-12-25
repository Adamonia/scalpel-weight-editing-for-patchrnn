import torch,numpy as np
from model import *
torch.set_num_threads(1)
m=load();x,y,c,t=diag();X=torch.from_numpy(np.asarray(x));y=torch.tensor(np.asarray(y)).long()
with torch.no_grad():
    o=m(X);p=o.argmax(1)
    print(c,y.bincount(),p.bincount(),(p==y).float().mean(),F.cross_entropy(o,y),torch.bincount(y*2+p,minlength=4))
    for n,v in m.state_dict().items():
        print(n,v.shape,v.mean().item(),v.std().item(),v.min().item(),v.max().item())
    h=X
    for n in ['l1','l2','l3']:
        l=getattr(m,n);z=l(h);h=F.relu(z)
        a=(h>0).float().mean(0)
        print(n,'dead',(a==0).sum().item(),'alwayson',(a==1).sum().item(),'maxact',h.max().item())
        print(' act mean top',h.mean(0).sort().values[-8:])
        W=l.weight;rn=W.norm(dim=1);cn=W.norm(dim=0)
        print(' rownorm',rn.sort().values[:5],rn.sort().values[-6:],rn.argsort()[-6:])
        print(' colnorm',cn.sort().values[:5],cn.sort().values[-6:],cn.argsort()[-6:])
        print(' bias',l.bias.sort().values[:4],l.bias.sort().values[-4:])
        print(' sv',torch.linalg.svdvals(W)[:6])
    W=m.out.weight;print(W.norm(dim=1),m.out.bias,W.abs().max())
    print('colstats X',X.mean(0).abs().max(),X.std(0).max())
