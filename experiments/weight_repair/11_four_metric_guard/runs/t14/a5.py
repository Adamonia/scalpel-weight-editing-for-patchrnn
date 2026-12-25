import torch,model,numpy as np,copy
from a4 import met,prior,m,x,y
np.set_printoptions(precision=2,suppress=True,linewidth=190)
SV=[torch.linalg.svd(l.weight.detach(),full_matrices=False) for l in m.l]
z0=model.forward(m,x).detach();s0=z0.std()
def edit(pw,layers,k=None):
  q=copy.deepcopy(m)
  with torch.no_grad():
    for i in layers:
      U,S,V=SV[i];S2=S**pw*S[0]**(1-pw)
      if k: S2=S.clone();S2[:k]=torch.minimum(S[:k],S[k]*pw)
      q.l[i].weight.copy_((U*S2)@V)
    zz=model.forward(q,x);a=s0/zz.std();q.l[8].weight.mul_(a);q.l[8].bias.mul_(a)
    zz=model.forward(q,x);b=prior(zz);q.l[8].bias.add_(b)
  return q,zz,b
if __name__=='__main__':
 for L in([1,2,3,4,5,6,7],[0,1,2,3,4,5,6,7],[1,2,3],[4,5,6,7]):
  for pw in(.3,.4,.5,.6,.7,.8,.9):
   q,zz,b=edit(pw,L);print(L[0],L[-1],pw,met(zz),met(zz+b),b.numpy())
   if pw==.7:
     h=torch.from_numpy(x).flatten(1);pr=[]
     for l in q.l[:-1]:
       h=torch.relu(l(h)).detach();s=torch.linalg.svdvals(h-h.mean(0));pr.append(round(float((s**2).sum()**2/(s**4).sum()),2))
     print('   PR',pr)
     p=(zz+b).argmax(1).numpy();print('   recall',[round(float((p[y==j]==j).mean()),2) for j in range(10)])
 for k in(1,2,3,5):
  for f in(1,1.5,2):
   q,zz,b=edit(f,range(1,8),k);print('cap top',k,f,met(zz),met(zz+b))
