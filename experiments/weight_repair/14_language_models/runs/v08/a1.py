import torch,numpy as np
from model import *
import model as M
from sklearn.metrics import confusion_matrix
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
print(cn,np.bincount(y),FEATURES.shape,EDGES.shape)
for n,p in m.state_dict().items():
    s=torch.linalg.svdvals(p) if p.dim()==2 else p
    print(n,tuple(p.shape),'mean %.4f std %.4f max %.3f'%(p.mean(),p.std(),p.abs().max()),'top',s[:6].numpy().round(3),'min',s.min().item())
    if p.dim()==2:
        r=p.norm(dim=1);c=p.norm(dim=0);print('  row',np.sort(r.numpy()).round(2)[[0,1,2,-3,-2,-1]],r.median().item(),'col',np.sort(c.numpy()).round(2)[[0,1,2,-3,-2,-1]],c.median().item())
N=len(FEATURES);deg=torch.bincount(EDGES[1],minlength=N).numpy()
print('deg q',np.percentile(deg,[0,10,25,50,75,90,99,100]),'self loops',(EDGES[0]==EDGES[1]).sum().item())
with torch.no_grad():
    L=m(FEATURES,EDGES);h=FEATURES
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(h);b=n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]]));z=a+b
        print('layer',i,'own norm',a.norm(dim=1).median().item(),'nb norm',b.norm(dim=1).median().item(),b.norm(dim=1).max().item())
        for lo,hi in[(0,1),(2,3),(4,9),(10,29),(30,999)]:
            k=(deg>=lo)&(deg<=hi);print('  deg',lo,hi,k.sum(),'|z| med',z[k].norm(dim=1).median().item())
        if i<2: h=F.relu(z);print('  dead',(h.max(0).values==0).sum().item(),'act freq',np.percentile((h>0).float().mean(0),[0,25,50,75,100]).round(2))
p=L.argmax(1).numpy();print('all pred',np.bincount(p));q=p[x]
print('acc',(q==y).mean());print(confusion_matrix(y,q))
d=deg[x]
for lo,hi in[(1,1),(2,2),(3,4),(5,9),(10,29),(30,999)]:
    k=(d>=lo)&(d<=hi);print('deg',lo,hi,k.sum(),'acc',(q==y)[k].mean() if k.any() else None,'pred',np.bincount(q[k],minlength=3),'true',np.bincount(y[k],minlength=3))
