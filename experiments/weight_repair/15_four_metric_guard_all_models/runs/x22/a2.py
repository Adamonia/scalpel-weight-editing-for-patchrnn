from model import *
import model as M
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=torch.tensor(np.asarray(y));X,E=M.FEATURES,M.EDGES;N=len(X)
print('zeros/dups/uniq')
for n,w in m.named_parameters():
  print(n,'zeros',(w==0).sum().item(),'uniq',w.unique().numel(),w.numel(),end=' ')
  if w.dim()==2:
    for d,W in (('row',w),('col',w.T)):
      u=F.normalize(W,dim=1);g=u@u.T;g.fill_diagonal_(0);i=g.abs().argmax().item();r=(W-W.mean(1,keepdim=True))/W.std(1,keepdim=True);k=(r**4).mean(1)
      print(d,'maxcos %.2f'%g.flatten()[i],divmod(i,len(W)),'kurt top',[(j.item(),round(k[j].item(),1)) for j in k.topk(min(3,len(k))).indices],end=' ')
  print()
def s(tag,A=None):
  L=(m(X,E) if A is None else A)[x];p=L.argmax(1);rec=[(p[y==k]==k).float().mean().item() for k in range(3)]
  return '%s acc %.3f ce %.3f rec %s'%(tag,(p==y).float().mean(),F.cross_entropy(L,y),np.round(rec,2)),(p==y).float().mean().item(),F.cross_entropy(L,y).item()
print(s('base')[0])
P=dict(m.named_parameters())
for n,w in P.items():
  for f in (0,.5,.75,1.25,1.5):
    o=w.clone();w*=f;print(s(n+' x%s'%f)[0]);w.copy_(o)
base=s('')[1:]
# ablate each hidden unit
for l in (0,1):
  r=[]
  for u in range(64):
    a,b=m.own[l+1].weight,m.nb[l+1].weight;oa,ob=a[:,u].clone(),b[:,u].clone();a[:,u]=0;b[:,u]=0
    q=s('');r.append((round(q[2]-base[1],3),round(q[1]-base[0],3),u));a[:,u]=oa;b[:,u]=ob
  r.sort();print('ablate layer',l,'best',r[:6],'worst',r[-6:])
A=m(X,E);p=A.argmax(1);deg=torch.zeros(N).index_add_(0,E[1],torch.ones(E.shape[1]))
V=torch.zeros(N,3).index_add_(0,E[1],F.one_hot(p[E[0]],3).float());ag=(V.argmax(1)==p).float()
for a,b in [(1,2),(2,3),(3,5),(5,10),(10,20),(20,40),(40,999)]:
  k=(deg>=a)&(deg<b);print('deg',a,k.sum().item(),'agree w nb majority %.3f'%ag[k].mean(),'pred share',np.round(np.bincount(p[k],minlength=3)/k.sum().item(),2),'nb share',np.round((V[k].sum(0)/V[k].sum()).numpy(),2),'mean logits',np.round(A[k].mean(0).numpy(),1))
print('feature colnorm outliers own0/nb0');cs=F.cosine_similarity(m.own[0].weight,m.nb[0].weight,dim=1);print(np.round(cs.numpy(),2))
print(np.round(F.cosine_similarity(m.own[1].weight,m.nb[1].weight,dim=1).numpy(),2));print(F.cosine_similarity(m.own[2].weight,m.nb[2].weight,dim=1), m.own[2].weight@m.nb[2].weight.T)
