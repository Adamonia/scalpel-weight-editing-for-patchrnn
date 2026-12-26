import torch,numpy as np
from model import *
from scipy.optimize import nnls
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y);A={}
for i in range(3):
    for k in('b1','b2'): getattr(m.body[i],k).register_forward_hook(lambda k_,i_,o,n=(i,k):A.__setitem__(n,i_[0]))
lo=forward(m,x).numpy()
def est(idx,ks):
    M=[];t=[]
    for n in ks:
        b=getattr(m.body[n[0]],n[1]);s=b.running_var.sqrt().numpy();mu=b.running_mean.numpy();v=b.running_var.numpy()
        a=A[n].numpy()
        f1=np.stack([a[idx][y[idx]==j].mean((0,2,3)) for j in range(10)],1);f2=np.stack([(a[idx][y[idx]==j]**2).mean((0,2,3)) for j in range(10)],1)
        M+=[f1/s[:,None],(f2-2*mu[:,None]*f1+mu[:,None]**2)/v[:,None]];t+=[mu/s,np.ones_like(v)]
    M=np.concatenate(M);t=np.concatenate(t);M=np.vstack([M,30*np.ones(10)]);t=np.append(t,30)
    w,r=nnls(M,t);u=np.full(10,.1);return w,r,np.linalg.norm(M@u-t)
al=np.arange(len(y));print(c)
for ks in ([(2,'b2')],[(2,'b1')],[(1,'b2')],[(1,'b1')],[(0,'b2')],[(2,'b1'),(2,'b2')],list(A)):
    w,r,ru=est(al,ks);print(ks if len(ks)<3 else 'all',w,'resid %.2f uniform %.2f'%(r,ru))
rng=np.random.default_rng(0);B=np.stack([est(rng.choice(al,300),[(2,'b1'),(2,'b2')])[0] for _ in range(100)]);print('boot sd',B.std(0))
w=est(al,[(2,'b1'),(2,'b2')])[0]
def met(p):
    C=np.zeros((10,10));np.add.at(C,(y,p),1);r=C.diagonal()/C.sum(1);f=2*C.diagonal()/(C.sum(0)+C.sum(1));return np.array([(p==y).mean(),r.mean(),f.mean()]),r
pr=np.exp(lo-lo.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True);print('mean softmax',pr.mean(0),'pred',np.bincount(lo.argmax(1),minlength=10))
print('base',*met(lo.argmax(1)))
for tau in(.25,.5,.75,1,1.25,1.5): print('LA tau',tau,*met((lo-tau*np.log(np.maximum(w,.005))).argmax(1)))
# BM of label shift: p(true) from diag consistent prior: iterative prior matching to balanced labels
