from model import *
import copy
m=load();x,y,c,t=diag();X=torch.tensor(np.asarray(x)).flatten(1);Y=torch.tensor(np.asarray(y))
def ev(n,q):
    with torch.no_grad(): lo=q(X)
    p=lo.argmax(1);r=[float((p[Y==k]==k).float().mean()) for k in range(10)]
    print(f"{n:28s} acc {float((p==Y).float().mean()):.3f} bal {np.mean(r):.3f} CE {float(F.cross_entropy(lo,Y)):.3f}",np.round(r,2))
ev("base",m)
def act(q,upto):
    h=X
    with torch.no_grad():
        for l in q.l[:upto]: h=F.relu(l(h))
    return h
# 1 low rank per layer (drops noise bulk)
for r in (4,8,16,32):
    for ls in (range(1,8),[0]):
        q=copy.deepcopy(m)
        for i in ls:
            U,S,V=torch.linalg.svd(q.l[i].weight.data,full_matrices=False);q.l[i].weight.data=(U[:,:r]*S[:r])@V[:r]
        ev(f"rank{r} L{list(ls)[0]}..",q)
# 2 remove logit offset
q=copy.deepcopy(m)
with torch.no_grad(): q.l[8].bias.data-=q(X).mean(0)
ev("center logits",q)
# 3 amplify weak singular directions (rank k0..k1)
for ls in ([1],[2],[1,2,3],range(1,8),[7]):
  for lo_,hi in ((2,4),(2,8),(4,12)):
    for g in (1.3,1.7):
        q=copy.deepcopy(m)
        for i in ls:
            U,S,V=torch.linalg.svd(q.l[i].weight.data,full_matrices=False);S[lo_:hi]*=g;q.l[i].weight.data=(U*S)@V
        ev(f"amp L{list(ls)[0]}-{list(ls)[-1]} {lo_}:{hi} x{g}",q)
# 4 label-free: equalise activation PCs 3..6 at the input of a layer, mean kept
for i in (2,3,4):
  for g in (1.5,2.5,4):
    q=copy.deepcopy(m);h=act(q,i);mu=h.mean(0);_,_,V=torch.linalg.svd(h-mu,full_matrices=False);P=V[2:6].T@V[2:6]
    W=q.l[i].weight.data;D=(g-1)*W@P;q.l[i].weight.data=W+D;q.l[i].bias.data-=D@mu
    ev(f"PC3-6 into L{i} x{g}",q)
# 5 input gain
for g in (.7,1.4): 
    q=copy.deepcopy(m);q.l[0].weight.data*=g;ev(f"L0 x{g}",q)
