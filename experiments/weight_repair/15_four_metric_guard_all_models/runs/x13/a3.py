import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
L=forward(m,x).numpy();P=torch.tensor(L).softmax(1).numpy();p=L.argmax(1)
print('pred count',np.bincount(p,minlength=10),'mean prob',P.mean(0)*300,'true',np.bincount(y))
A=np.full((10,10),np.nan);D=A.copy()
for a in range(10):
  for b in range(10):
    if a!=b:
      u=(L[y==a,a]-L[y==a,b]);v=(L[y==b,a]-L[y==b,b]);A[a,b]=(u[:,None]>v[None]).mean();D[a,b]=(np.median(u)+np.median(v))/2
print('pair AUC');print(A);print('mid offset of l_a-l_b (neg = a disadvantaged)');print(D)
rng=np.random.RandomState(0)
print('conf',P.max(1).mean(),'acc',(p==y).mean(),'NLL',-np.log(P[np.arange(300),y]+1e-12).mean(),'per class NLL',[round(float(-np.log(P[y==k,k]+1e-12).mean()),2) for k in range(10)])
# label-free EM prior shift (Saerens), uniform target
b=np.zeros(10)
for _ in range(300):
    q=np.exp(L+b-(L+b).max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=0.3*np.log(q.mean(0)*10)
b-=b.mean();p2=(L+b).argmax(1);print('uniform-marginal bias',b,'acc',(p2==y).mean(),'recall',np.array([(p2[y==k]==k).mean() for k in range(10)]))
for i,l in enumerate(m.l):
    W=l.weight;U,S,V=torch.linalg.svd(W,full_matrices=False)
    R=W-(U[:,:10]*S[:10])@V[:10];k=((R-R.mean())**4).mean()/R.var()**2
    ks=((l.bias-l.bias.mean())**4).mean()/l.bias.var()**2
    print(i,'resid std %.4f kurt %.2f | bias std %.4f kurt %.2f'%(R.std(),k,l.bias.std(),ks),'sv5-12',S[4:12].numpy(),'sv med %.3f'%S.median(),'near0 frac',float((W.abs()<1e-3).float().mean()))
# effective linear state: relu-region diversity and dimension by depth
h=torch.from_numpy(x).flatten(1)
for i,l in enumerate(m.l[:-1]):
    z=l(h);h=z.relu();s=torch.linalg.svdvals(h-h.mean(0))**2;print(i,'part.ratio %.2f'%(s.sum()**2/(s**2).sum()),'active frac %.2f'%(z>0).float().mean(),'varying units',int((((z>0).float().mean(0)>.02)&((z>0).float().mean(0)<.98)).sum()))
