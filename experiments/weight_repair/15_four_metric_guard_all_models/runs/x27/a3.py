import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y);e=EDGES;N=len(FEATURES)
deg=torch.bincount(e[1],minlength=N).float()
h=FEATURES;H=[h];Nb=[]
for i in range(3):
  s=torch.zeros_like(h).index_add_(0,e[1],h[e[0]]);Nb.append(s);z=m.own[i](h)+m.nb[i](s);h=F.relu(z) if i<2 else z;H.append(h)
L=H[3];P=L.argmax(1).numpy();p=P[x]
hom=(P[e[0]]==P[e[1]]).mean();print('pred homophily',hom)
v=torch.zeros(N,3).index_add_(0,e[1],F.one_hot(torch.tensor(P),3).float()[e[0]])
nv=v.argmax(1).numpy()[x];print('neighbor vote acc',(nv==y).mean())
for a,b in[(2,1),(1,2),(2,0),(1,0),(0,2),(0,1)]:
  i=(y==a)&(p==b);g=(L[x][i][:,b]-L[x][i][:,a]).numpy();print(a,'->',b,i.sum(),'margin',np.sort(g),'deg',deg[x][i].numpy().astype(int),'nbvote',nv[i])
print('bias sweep on class1/2')
for b1 in(0,-.2,-.5,-1,-1.5):
  for b2 in(0,.5):
    q=(L[x]+torch.tensor([0,b1,b2])).argmax(1).numpy();print(b1,b2,(q==y).mean().round(3),np.bincount(q),[(q==y)[y==c].mean().round(2) for c in range(3)])
# unit class-separation: contribution of each unit in layer2 to margin 2-1 in errors vs correct class-2
O=m.own[2].weight;B=m.nb[2].weight
for k,nm in((2,'layer1 out'),):
  c=H[2][x]*(O[1]-O[2])+Nb[2][x]*(B[1]-B[2]);er=(y==2)&(p==1);ok=(y==2)&(p==2)
  d=(c[er].mean(0)-c[ok].mean(0));o=d.argsort(descending=True)[:8];print('units',o.tolist(),d[o].numpy(),'er',c[er].mean(0)[o].numpy(),'ok',c[ok].mean(0)[o].numpy(),'cl1',c[y==1].mean(0)[o].numpy())
# feature-only centroid classifier as reference, leave-one-out
X=F.normalize(FEATURES+Nb[0]);X=X[x];yy=torch.tensor(y);r=[]
for i in range(300):
  k=torch.ones(300,dtype=bool);k[i]=0;C=torch.stack([X[k&(yy==c)].mean(0) for c in range(3)]);C=F.normalize(C-X[k].mean(0));r.append((C@(X[i]-X[k].mean(0))).argmax().item())
r=np.array(r);print('centroid LOO',(r==y).mean(),'on 2->1 errors',np.bincount(r[er],minlength=3),'1->2',np.bincount(r[(y==1)&(p==2)],minlength=3))
# row / col / element outliers vs init scale
for n,q in m.named_parameters():
  if q.dim()==2:
    z=(q-q.mean())/q.std();print(n,'zeros',(q==0).sum().item(),'|z|>5',(z.abs()>5).sum().item(),'rowmean max',(q.mean(1)*q.shape[1]**.5/q.std()).abs().topk(3),'colmean',(q.mean(0)*q.shape[0]**.5/q.std()).abs().topk(3))
    u=F.normalize(q,dim=1);G=(u@u.T).fill_diagonal_(0);u=F.normalize(q,dim=0);K=(u.T@u).fill_diagonal_(0);print('  max cos rows %.2f min %.2f cols %.2f %.2f'%(G.max(),G.min(),K.max(),K.min()),'uniq',q.unique().numel(),q.numel())
