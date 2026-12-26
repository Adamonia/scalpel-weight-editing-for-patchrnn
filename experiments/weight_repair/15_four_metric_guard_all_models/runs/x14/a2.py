import torch,numpy as np
from scipy.optimize import nnls
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y);st={}
for n,l in m.named_modules():
    if n: l.register_forward_hook(lambda mod,i,o,n=n: st.__setitem__(n,(i[0].detach(),o.detach())))
with torch.no_grad(): z=forward(m,x).numpy()
print('n',np.bincount(y))
# class prior that explains BN running stats (moment matching)
def prior(names):
    A=[];b=[]
    for n in names:
        l=m.get_submodule(n);i=st[n][0];mu=l.running_mean;sd=l.running_var.sqrt();i=(i-mu[None,:,None,None])/sd[None,:,None,None]
        A+= [np.stack([i[y==k].mean((0,2,3)).numpy() for k in range(10)],1)]; b+=[np.zeros(len(mu))]
        A+= [np.stack([(i[y==k]**2).mean((0,2,3)).numpy() for k in range(10)],1)*.5]; b+=[np.ones(len(mu))*.5]
    A=np.concatenate(A);b=np.concatenate(b)
    w,_=nnls(np.r_[A,30*np.ones((1,10))],np.r_[b,30]);u=np.bincount(y)/len(y)
    return w,np.sqrt(((A@u-b)**2).mean()),np.sqrt(((A@w-b)**2).mean())
for ns in (['body.0.b2'],['body.1.b1'],['body.1.b2'],['body.2.b1'],['body.2.b2'],['body.1.b2','body.2.b1','body.2.b2']): print(ns,*prior(ns))
P=np.exp(z-z.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print('mean soft pred',P.mean(0))
for k in (3,6):print(c[k],'mean logits',z[y==k].mean(0),'rank of true',(z[y==k]>z[y==k][:,[k]]).sum(1))
# AUC per class logit margin
from scipy.stats import rankdata
for k in range(10):
    s=z[:,k]-np.delete(z,k,1).max(1);r=rankdata(s);p=(y==k);print(c[k],'auc %.3f'%((r[p].sum()-p.sum()*(p.sum()+1)/2)/p.sum()/(~p).sum()),'med margin %.2f'%np.median(s[p]))
