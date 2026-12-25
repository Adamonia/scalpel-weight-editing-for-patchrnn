import numpy as np,torch
from model import *
m=load();x,y,cn,t=diag();y=torch.from_numpy(np.asarray(y))
with torch.no_grad():
    h=m.f(torch.from_numpy(x).unsqueeze(1)*5);z=h.mean(2)+h.max(2)[0];l=m.fc(z)
    print('conf',l.softmax(1).max(1)[0].mean().item(),'acc',(l.argmax(1)==y).float().mean().item())
    W=m.fc.weight
    mu=torch.stack([z[y==c].mean(0) for c in range(10)]);mu-=mu.mean(0)
    Wc=W-W.mean(0)
    C=torch.nn.functional.normalize(Wc,dim=1)@torch.nn.functional.normalize(mu,dim=1).T
    print(C.diag(),C.argmax(1))
    for g in (0.5,1.5):
        for n,p in m.named_parameters():
            if n.endswith('weight') and p.dim()>1:
                p*=g;o=m(torch.from_numpy(x)*5);print(n,g,(o.argmax(1)==y).float().mean().item());p/=g
