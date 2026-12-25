import torch,numpy as np
from scipy.optimize import nnls
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=M.load(); x,y,c,_=M.diag(); y=torch.as_tensor(y).long()
act={}
for n,mod in m.named_modules():
    if isinstance(mod,(torch.nn.BatchNorm2d,torch.nn.Linear)):
        mod.register_forward_hook(lambda s,i,o,n=n:act.__setitem__(n,i[0]))
with torch.no_grad(): L=M.forward(m,x)
def prior(idx,names):
    A=[];B=[]
    for n in names:
        bn=dict(m.named_modules())[n];s=bn.running_var.sqrt()
        A.append(torch.stack([act[n][idx][y[idx]==k].mean((0,2,3))/s for k in range(10)],1));B.append(bn.running_mean/s)
    A=torch.cat(A).numpy().astype(float);B=torch.cat(B).numpy().astype(float)
    A=np.vstack([A,100*np.ones(10)]);B=np.append(B,100.)
    p,r=nnls(A,B);u=np.linalg.norm(A@(np.ones(10)/10)-B);return p,r,u
al=torch.arange(300)
S=[['body.2.b2'],['body.2.b1'],['body.1.b2'],['body.2.b1','body.2.b2'],['body.1.b1','body.1.b2','body.2.b1','body.2.b2']]
for s in S:
    p,r,u=prior(al,s); print(s,p,'resid %.3f uniform %.3f'%(r,u))
g=torch.Generator().manual_seed(0)
P=np.stack([prior(torch.cat([(y==k).nonzero()[:,0][torch.randint((y==k).sum(),((y==k).sum(),),generator=g)] for k in range(10)]),S[3])[0] for _ in range(50)])
print('boot mean',P.mean(0),'sd',P.std(0))
def met(l):
    p=l.argmax(1);cm=torch.zeros(10,10)
    for a,b in zip(y,p): cm[a,b]+=1
    r=cm.diag()/cm.sum(1);f=2*cm.diag()/(cm.sum(0)+cm.sum(1))
    return 'acc %.3f bal %.3f f1 %.3f'%((p==y).float().mean(),r.mean(),f.mean()),r.numpy()
for s in S[:1]+S[3:]:
    p=np.maximum(prior(al,s)[0],.01);p/=p.sum()
    for t in (0,.5,.75,1,1.25,1.5): print(s[-1],len(s),t,*met(L-t*torch.tensor(np.log(p)).float()))
pr=torch.softmax(L,1);print('mean softmax',pr.mean(0).numpy(),'NLL',torch.nn.functional.cross_entropy(L,y).item())
top=L.argmax(1)
for k in (3,4,5,6):
    i=y==k; print(c[k],'p(true) quantiles',np.quantile(pr[i,k].numpy(),[.1,.25,.5,.75,.9]))
# errors in both directions between head and tail
