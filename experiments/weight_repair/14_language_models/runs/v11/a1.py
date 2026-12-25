import torch,numpy as np,model as M
from sklearn.metrics import confusion_matrix,accuracy_score as A,f1_score,balanced_accuracy_score as B,matthews_corrcoef as C
torch.set_grad_enabled(False)
m=M.load();x,y,c,t=M.diag();x=np.array(x);y=np.array(y);print(c,np.bincount(y),x[:5],len(set(x)))
X,E=M.FEATURES,M.EDGES;n=len(X);d=torch.bincount(E[1],minlength=n).numpy()
print(X.shape,E.shape,'self loops',int((E[0]==E[1]).sum()),'feat',X.min(),X.max(),X.sum(1).mean(),X.norm(dim=1).mean(),'deg q',np.percentile(d,[0,10,25,50,75,90,99,100]))
for k,p in m.named_parameters():
  print(k,tuple(p.shape),'mean %.4f std %.4f max %.3f norm %.3f'%(p.mean(),p.std(),p.abs().max(),p.norm()),'nan',int(p.isnan().sum()),'zeros',int((p==0).sum()))
  if p.dim()==2:
    r=p.norm(dim=1);q=p.norm(dim=0);print('  rows',np.round(np.sort(r.numpy())[[0,1,2,-3,-2,-1]],3),'cols',np.round(np.sort(q.numpy())[[0,1,2,-3,-2,-1]],3),'sv',np.round(torch.linalg.svdvals(p)[:6].numpy(),2))
  else: print('  ',np.round(p.numpy()[:],2))
def met(l,s=''):
  p=l.argmax(1).numpy();print(s,'acc %.3f bal %.3f f1 %.3f mcc %.3f'%(A(y,p),B(y,p),f1_score(y,p,average='macro'),C(y,p)));return p
L=M.forward(m,x);p=met(L);print(confusion_matrix(y,p),L.mean(0),L.std(0))
dd=d[x]
for a,b in [(1,1),(2,2),(3,4),(5,9),(10,19),(20,49),(50,999)]:
  k=(dd>=a)&(dd<=b)
  if k.sum():print('deg',a,b,k.sum(),'acc %.3f'%(p[k]==y[k]).mean(),'maxlogit %.1f'%L[k].abs().max(1)[0].median(),confusion_matrix(y[k],p[k],labels=[0,1,2]).tolist())
print('all preds',np.bincount(M.forward(m,np.arange(n)).argmax(1).numpy()))
h=X
for i in range(3):
  o=m.own[i](h);g=m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]))
  z=o+g;print('L',i,'own rms',o.pow(2).mean().sqrt(),'nb rms',g.pow(2).mean().sqrt(),'med',o.abs().median(),g.abs().median())
  if i<2:
    h=z.relu();f=(h>0).float().mean(0);print(' active frac',np.round(np.sort(f.numpy()),2),'maxmean',np.round(np.sort(h.mean(0).numpy())[-6:],2))
