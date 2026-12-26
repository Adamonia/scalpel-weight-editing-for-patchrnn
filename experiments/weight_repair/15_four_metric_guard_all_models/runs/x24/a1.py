import torch,numpy as np
from model import *
from model import _g
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);print(c,np.bincount(y),{k:_g[k].shape for k in _g})
E=EDGES;N=len(FEATURES);deg=torch.bincount(E[1],minlength=N)
print(N,'deg q',np.quantile(deg.numpy(),[0,.1,.25,.5,.75,.9,.99,1]),'self loops',(E[0]==E[1]).sum(),'dup',E.shape[1]-torch.unique(E,dim=1).shape[1])
F_=FEATURES;print('feat',F_.mean(),F_.std(),F_.sum(1).mean(),'rownorm',F_.norm(dim=1).mean(),(F_!=0).sum(1).float().mean(),'zero feats',(F_.abs().sum(0)==0).sum())
with torch.no_grad():
  h=F_;H=[]
  for i,(o,n) in enumerate(zip(m.own,m.nb)):
    a=torch.zeros_like(h).index_add_(0,E[1],h[E[0]]);A=o(h);B=n(a);z=A+B
    print('layer',i,'own std',A.std(0).mean(),'nb std',B.std(0).mean())
    H.append((A,B,z));h=F.relu(z) if i<2 else z
    if i<2: print(' dead',((z>0).float().mean(0)<.01).nonzero().flatten().tolist(),'on',((z>0).float().mean(0)>.99).nonzero().flatten().tolist(),'mean act',np.round(h.mean(0).numpy(),2))
  P=h.argmax(1).numpy();p=P[x]
  print('acc',(p==y).mean());C=np.zeros((3,3),int);np.add.at(C,(y,p),1);print(C,'all pred',np.bincount(P)/N,'logit mean',h.mean(0),h.std(0))
  d=deg.numpy()[x]
  for lo,hi in((0,1),(1,2),(2,3),(3,5),(5,10),(10,20),(20,999)):
    s=(d>=lo)&(d<hi)
    if s.any(): print('deg',lo,hi,s.sum(),(p[s]==y[s]).mean(),np.bincount(p[s],minlength=3),np.bincount(y[s],minlength=3),'logit',h[x[s]].mean(0).numpy(), 'own/nb only L2',[(H[2][j][x[s]].argmax(1).numpy()==y[s]).mean() for j in(0,1)])
  sd=m.state_dict()
  for k,v in sd.items():
    if v.dim()==2:
      S=torch.linalg.svdvals(v);print(k,'sv',np.round(S[:8].numpy(),2),np.round(S[-4:].numpy(),3))
      for ax in(1,0):
        n=v.norm(dim=ax);z=(n-n.median())/(1.48*(n-n.median()).abs().median());t=z.abs().argsort(descending=True)[:5];print('  rownorm' if ax else '  colnorm',n.median(),[(int(i),round(float(n[i]),3),round(float(z[i]),1)) for i in t])
    else:print(k,np.round(v.numpy(),3))
