import torch;torch.set_num_threads(1)
from model import *
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
m=load();x,y,_,_=diag();y=torch.as_tensor(y);X=torch.from_numpy(np.asarray(x));h=X.flatten(1)
with torch.no_grad():
  o=m(X)
  M=torch.stack([o[y==c].mean(0) for c in range(10)]);print('mean logits rows=true\n',M)
  print('conf',o.softmax(1).max(1).values.mean(),'loss',F.cross_entropy(o,y))
  for a,b in [(1,5),(8,6),(4,1),(7,0),(4,5),(3,6),(7,9)]:
    d=o[:,a]-o[:,b];pa,pb=d[y==a],d[y==b]
    print(a,b,'mean',pa.mean().item(),pb.mean().item(),'std',pa.std().item(),pb.std().item(),'auc',(pa[:,None]>pb[None]).float().mean().item())
  # input scale/shift sensitivity
  for s in (.5,.8,1,1.25,2): print('scale',s,(m(X*s).argmax(1)==y).float().mean().item(),end=' ')
  for s in (-1,-.5,-.2,.2,.5,1): print('shift',s,(m(X+s).argmax(1)==y).float().mean().item(),end=' ')
  print()
  W=m.l[0].weight; C=W.norm(dim=0).reshape(32,33);print('col norm by mel',C.mean(1),'\nby time',C.mean(0))
  print('X mel mean',X.mean((0,2)),'\nstd',X.std((0,2)),'\ntime mean',X.mean((0,1)))
  # rank of activations and signal overlap
  a=h;prev=None
  for i,l in enumerate(m.l[:-1]):
    U,S,V=torch.linalg.svd(l.weight,full_matrices=False)
    if prev is not None: print(i,'overlap in-V with prev U',(V[:7]@prev[:,:7]).abs().max(1).values, 'proj',(V[:7]@prev[:,:7]).norm(dim=1), end='')
    prev=U;z=l(a);a=F.relu(z)
    ac=a-a.mean(0);s=torch.linalg.svdvals(ac)**2;print(' actvar',(s/s.sum())[:7], 'bias·act',(l.bias@a.mean(0)/a.mean(0).norm()).item())
    # low-rank test
  for r in (3,4,5,6,8,16):
    m2=load()
    for l in m2.l[1:-1]:
      U,S,V=torch.linalg.svd(l.weight,full_matrices=False);l.weight.copy_(U[:,:r]*S[:r]@V[:r])
    print('rank',r,(m2(X).argmax(1)==y).float().mean().item())
  for i in range(9):
    r=[]
    for f in (.5,.7,.85,1.15,1.4,2):
      m2=load();m2.l[i].weight.mul_(f);r.append(round((m2(X).argmax(1)==y).float().mean().item(),3))
    m2=load();m2.l[i].bias.zero_();print('scale layer',i,r,'zero bias',(m2(X).argmax(1)==y).float().mean().item())
  # identity-skip each layer
