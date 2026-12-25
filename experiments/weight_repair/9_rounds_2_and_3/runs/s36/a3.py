import torch,numpy as np;torch.set_num_threads(1);np.set_printoptions(precision=3,suppress=True,linewidth=180)
import model
from scipy.optimize import nnls
m=model.load();X,y,names,_=model.diag();y=np.asarray(y)
io={}
bn=[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
for n,k in bn: k.register_forward_hook(lambda s,i,o,n=n:io.__setitem__(n,i[0]))
with torch.no_grad(): L=model.forward(m,X)
print('n per class',np.bincount(y))
# test: which class mixture explains the stored running mean / second moment of each BN?
for n,k in bn:
    x=io[n];rm=k.running_mean.numpy();rv=k.running_var.numpy();sd=np.sqrt(rv)
    A=np.stack([(x[y==c].mean((0,2,3)).numpy())/sd for c in range(10)],1)
    B=np.stack([((x[y==c]**2).mean((0,2,3)).numpy())/rv for c in range(10)],1)
    t=np.r_[rm/sd,(rv+rm**2)/rv]
    M=np.r_[A,B];w=10.
    p,_=nnls(np.r_[M,w*np.ones((1,10))],np.r_[t,w])
    u=np.bincount(y)/300.
    print(n,'rms resid mean: diagmix %.3f nnls %.3f | second: %.3f -> %.3f'%tuple(np.sqrt(np.mean(v**2)) for v in (A@u-rm/sd,A@p-rm/sd,B@u-t[len(rm):],B@p-t[len(rm):])),'pi',p)
x=io['body.2.b2'];b=m.body[2].b2
mu=x.mean((0,2,3));v=x.var((0,2,3))
z=((mu-b.running_mean)/b.running_var.sqrt()).detach()
# is the mean shift explained by a direction of c2? 
W=m.body[2].c2.weight.detach();U,S,V=torch.linalg.svd(W.flatten(1),full_matrices=False)
d=(mu-b.running_mean).detach();print('S',S[:12].numpy());print('shift on U (frac)',((U.T@d)**2/(d@d))[:12].numpy())
dv=(v/b.running_var).detach()
print('corr |z| with var ratio',np.corrcoef(z.abs(),dv)[0,1])
# replace stats with diag stats (causal probe only)
for tag in ('mean','var','both'):
    s=(b.running_mean.clone(),b.running_var.clone())
    if tag!='var': b.running_mean.copy_(mu)
    if tag!='mean': b.running_var.copy_(v)
    with torch.no_grad(): P=model.forward(m,X).argmax(1).numpy()
    print(tag,(P==y).mean(),[round((P[y==c]==c).mean(),2) for c in range(10)])
    b.running_mean.copy_(s[0]);b.running_var.copy_(s[1])
