from model import *
import copy
m=load();x,y,names,t=diag();X=torch.from_numpy(x);Y=torch.from_numpy(y)
def nc(F_):
    F_=(F_-F_.mean(0))/(F_.std(0)+1e-6);C=torch.stack([F_[Y==c].sum(0) for c in range(10)]);n=torch.bincount(Y).float()
    ok=0
    for i in range(300):
        cc=C.clone();nn_=n.clone();cc[Y[i]]-=F_[i];nn_[Y[i]]-=1
        ok+=int(torch.cdist(F_[i:i+1],cc/nn_[:,None]).argmin()==Y[i])
    return ok/300
with torch.no_grad():
  for g in (5,15):
    h=X.unsqueeze(1)*g
    for i,l in enumerate(m.f):
        h=l(h)
        if i%3==2: print(g,i,"nc mean+max",nc(h.mean(2)+h.max(2)[0]),"time4",nc(F.adaptive_avg_pool1d(h,4).flatten(1)))
    p=h.mean(2)+h.max(2)[0]
    pc=p-p.mean(0);C=torch.stack([pc[Y==c].mean(0) for c in range(10)])
    S=F.normalize(m.fc.weight,dim=1)@F.normalize(C,dim=1).T
    print("fc row vs class centroid cos\n",S.numpy().round(2))
