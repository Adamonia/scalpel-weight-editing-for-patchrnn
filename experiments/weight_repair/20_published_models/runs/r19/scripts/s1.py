from model import *
m=load();sd=m.state_dict()
for n,p in sd.items():
    p=p.float();print(n,tuple(p.shape),"mean %.4g std %.4g max %.4g nan%d"%(p.mean(),p.std(),p.abs().max(),(~torch.isfinite(p)).sum()))
X,y,c,t=diag();y=torch.tensor(y)
O=forward(m,X);p=O.argmax(1)
print(c,"acc",(p==y).float().mean().item(),torch.bincount(y),torch.bincount(p))
torch.save(O,"base.pt")
