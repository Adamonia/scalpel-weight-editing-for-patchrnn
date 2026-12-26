import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y);e=EDGES;N=len(FEATURES)
np.set_printoptions(precision=2,suppress=True,linewidth=170)
W=m.own[0].weight;V=m.nb[0].weight
o=W.norm(dim=1).argsort(descending=True)[:10];print('rows',o.tolist(),W[o].norm(dim=1).numpy(),V[o].norm(dim=1).numpy())
print('cos own rows\n',F.normalize(W[o])@F.normalize(W[o]).T)
print('cos own/nb',F.cosine_similarity(W,V,dim=1)[o].numpy())
print('top feats',[W[i].abs().topk(6).indices.tolist() for i in o[:5]]);print('kurt',[(W[i]**4).mean().item()/(W[i]**2).mean().item()**2 for i in o])
for n in('own','nb'):
  A=getattr(m,n)[1].weight;print(n,'1 into: cols',o.tolist(),A[:,o].norm(dim=0).numpy());B=getattr(m,n)[2].weight
def run(m,cut=None,cutl=0,feat=FEATURES):
  h=feat;H=[]
  for i in range(3):
    z=m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,e[1],h[e[0]]));h=F.relu(z) if i<2 else z
    if cut is not None and i==cutl:h=h.clone();h[:,cut]=0
    H.append(h)
  return H
H=run(m);L=H[2]
f=lambda L:((L[x].argmax(1).numpy()==y).mean().round(4),F.cross_entropy(L[x],torch.tensor(y)).item().__round__(3),np.bincount(L[x].argmax(1),minlength=3).tolist())
print('base',f(L))
for l in(0,1):
  h=H[l][x];mu=h.mean(0)
  r=[(f(run(m,[j],l)[2]),j,round(mu[j].item(),2)) for j in range(64) if mu[j]>0]
  r.sort(key=lambda t:t[0][1]);print('layer',l,'ablation best');[print('  ',t) for t in r[:5]];print('  worst');[print('  ',t) for t in r[-3:]]
print('leave out own0',end=' ');
for n in('own','nb'):
  for i in range(3):
    m2=load();p=getattr(m2,n)[i].weight;p.zero_();print('zero',n,i,f(run(m2)[2]))
    m2=load();p=getattr(m2,n)[i];U,S,Vh=torch.linalg.svd(p.weight,full_matrices=False)
    for k in range(3):
      m2=load();q=getattr(m2,n)[i].weight;q-=S[k]*torch.outer(U[:,k],Vh[k]);print('   minus sv',k,round(S[k].item(),2),'Umax',U[:,k].abs().max().item().__round__(2),'Vmax',Vh[k].abs().max().item().__round__(2),f(run(m2)[2]))
for s in(.5,.7,.85,1.2,1.5):print('scale all nb',s,end=' ');m2=load();[q.weight.mul_(s) for q in m2.nb];print(f(run(m2)[2]))
# feature-space sanity
X=FEATURES;print('feat col mean of node with strange',[(X[:,j]>0).float().mean().item().__round__(3) for j in(449,286,444,184)])
yy=torch.tensor(y);G=torch.stack([X[x][yy==c].mean(0)-X[x].mean(0) for c in range(3)]);print('proj own rows on class means\n',(W[o]@G.T))
print('nb\n',V[o]@G.T)
print('logit out weights own2\n',m.own[2].weight.numpy(),'\n',m.nb[2].weight.numpy())
