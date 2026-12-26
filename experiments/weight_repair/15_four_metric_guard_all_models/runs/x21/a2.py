import torch,numpy as np,model as M
torch.set_grad_enabled(False)
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load();x,y,c,t=M.diag();y=torch.tensor(np.asarray(y));x=np.asarray(x);E=M.EDGES;X=M.FEATURES
deg=torch.bincount(E[1],minlength=len(X)).float()
def st():
    l=M.forward(m,x);return round((l.argmax(1)==y).float().mean().item(),3),round(torch.nn.functional.cross_entropy(l,y).item(),3)
b=st();print(b)
P=dict(m.named_parameters())
for n,w in P.items():
    s=w.clone();r=[]
    for f in(-1,.25,.5,.7,.85,1.2,1.5,2,3): w.copy_(s*f);r.append(st())
    w.copy_(s);print(n,r)
# unit ablation / sign tests per hidden row, per matrix
H=[]
for n in('own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight'):
  for ax in(0,1):
    w=P[n]
    if w.shape[ax]==500: continue
    s=w.clone();R={}
    for f in(-1,0,2):
        a=[]
        for i in range(w.shape[ax]):
            w.select(ax,i).mul_(f);a.append(st());w.copy_(s)
        a=np.array(a);o=np.argsort(a[:,1])[:4];R[f]=[(int(i),*a[i].tolist()) for i in o]
    print(n,ax,R)
A,B=P['own.0.weight'],P['nb.0.weight']
cs=torch.nn.functional.cosine_similarity
print('cos own0/nb0',cs(A,B).numpy())
print('cos1',cs(P['own.1.weight'],P['nb.1.weight']).numpy())
print('cos2',cs(P['own.2.weight'],P['nb.2.weight']).numpy())
for n,w in P.items():
    if w.dim()==2:
        C=torch.nn.functional.normalize(w,dim=1);C=C@C.T;C.fill_diagonal_(0);z=(w-w.mean())/w.std();print(n,'maxcos',C.abs().max().item(),'kurt',z.pow(4).mean().item(),'top',w.abs().flatten().topk(5).values.numpy())
l=M.forward(m,x);p=l.softmax(1);print('conf',p.max(1).values.mean(),'logit mean',l.mean(0),'std',l.std(0))
for i in range(3): print(i,l[y==i].mean(0).numpy())
ll=M.forward(m,np.arange(len(X)));print('all pred',ll.argmax(1).bincount()/len(X))
pc=ll.argmax(1);print('edge homophily pred',(pc[E[0]]==pc[E[1]]).float().mean())
nb=torch.zeros(len(X),3).index_add_(0,E[1],torch.nn.functional.one_hot(pc,3).float()[E[0]])
maj=nb[x].argmax(1);print('neigh majority acc',(maj==y).float().mean())
fx=X.norm(dim=0);print('feature col vs own0 col corr',np.corrcoef(fx,A.norm(dim=0))[0,1],np.corrcoef(fx,B.norm(dim=0))[0,1])
