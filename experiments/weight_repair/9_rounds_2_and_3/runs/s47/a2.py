import torch;torch.set_num_threads(1)
from model import *
torch.set_printoptions(precision=2,sci_mode=False,linewidth=170)
m=load();x,y,_,_=diag();y=torch.as_tensor(y);h=torch.from_numpy(np.asarray(x)).flatten(1)
print('x',h.mean(),h.std())
with torch.no_grad():
  for i,l in enumerate(m.l):
    W=l.weight;S=torch.linalg.svdvals(W)
    z=l(h);a=F.relu(z) if i<8 else z
    rn=W.norm(dim=1);cn=W.norm(dim=0)
    # leave-one-out centroid probe
    def probe(a):
      ok=0
      C=torch.stack([a[y==c].sum(0) for c in range(10)]);n=y.bincount().float()
      for j in range(300):
        CC=C.clone();nn_=n.clone();CC[y[j]]-=a[j];nn_[y[j]]-=1
        ok+=int(((CC/nn_[:,None]-a[j]).norm(dim=1).argmin()==y[j]))
      return ok/300
    mu=torch.stack([a[y==c].mean(0) for c in range(10)])
    D=torch.cdist(mu,mu)
    print(i,'sv',S[:14],S[-1].item(),'\n rn',rn.min().item(),rn.median().item(),rn.max().item(),'cn',cn.min().item(),cn.median().item(),cn.max().item(),'top rn',rn.topk(4).values,'low',rn.topk(4,largest=False).values)
    print(' act norm',a.norm(dim=1).mean().item(),'dead',int((a.max(0).values<=0).sum()),'always',int((a.min(0).values>0).sum()),'std',a.std(0).topk(4).values,'meanpos',(z>0).float().mean().item(),'probe',probe(a), 'biasnorm',l.bias.norm().item())
    print(' minD',[(c,int(D[c].topk(2,largest=False).indices[1]),round((D[c].topk(2,largest=False).values[1]/D.mean()).item(),2)) for c in range(10)])
    u,c=torch.unique((W*1e6).round(),return_counts=True);print(' zeros',(W==0).sum().item(),'maxdup',c.max().item(),'kurt',(((W-W.mean())/W.std())**4).mean().item())
    h=a
  W=m.l[-1].weight;print(W.norm(dim=1),m.l[-1].bias);print(F.normalize(W)@F.normalize(W).T)
