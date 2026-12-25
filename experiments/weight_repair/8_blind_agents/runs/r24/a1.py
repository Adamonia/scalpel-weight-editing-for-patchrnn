import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();x=np.asarray(x,dtype='float32');y=np.asarray(y)
n=[l.split(' ',1)[1] for l in open('columns.txt').read().splitlines()]
f=lambda x:forward(m,x).detach().numpy()
L=f(x);p=L.argmax(1);print(c,np.bincount(y),'acc',(p==y).mean(),'pred',np.bincount(p),[(p[y==k]==k).mean() for k in(0,1)])
W=m.l1.weight.detach().numpy();cn=np.linalg.norm(W,axis=0)
X=torch.tensor(x,requires_grad=True);o=forward(m,x)
d=L[:,1]-L[:,0]
rng=np.random.default_rng(0)
print('col norm mean std min max uniq | corr y, corr margin | acc mean-abl, acc perm, slope')
for j in range(63):
  a=x.copy();a[:,j]=x[:,j].mean();la=f(a)
  q=[]
  for _ in range(10):
    b=x.copy();b[:,j]=rng.permutation(b[:,j]);q.append((f(b).argmax(1)==y).mean())
  h=x.copy();h[:,j]+=.5;g=x.copy();g[:,j]-=.5;h=f(h);g=f(g);s=((h[:,1]-h[:,0])-(g[:,1]-g[:,0])).mean()
  v=x[:,j];cc=lambda a:np.corrcoef(v,a)[0,1] if v.std()>0 else 0
  print('%2d %-28s %.3f %6.2f %5.2f %6.2f %6.2f %3d | %5.2f %5.2f | %.3f %.3f %6.2f'%(j,n[j],cn[j],v.mean(),v.std(),v.min(),v.max(),len(np.unique(v)),cc(y),cc(d),(la.argmax(1)==y).mean(),np.mean(q),s))
h=torch.tensor(x)
for l in('l1','l2','l3'):
  M=getattr(m,l);h=torch.relu(M(h));w=M.weight.detach()
  print(l,'dead',(h.max(0)[0]==0).sum().item(),'rows top',np.round(np.sort(w.norm(dim=1).numpy())[[0,1,-3,-2,-1]],2),'cols',np.round(np.sort(w.norm(dim=0).numpy())[[0,1,-3,-2,-1]],2),'sv',np.round(torch.linalg.svdvals(w)[:6].numpy(),2),'act top',np.round(h.mean(0).sort()[0][-4:].detach().numpy(),2))
