import numpy as np,torch
from scipy.optimize import nnls
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y)
A={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda s,i,o,n=n:A.__setitem__(n,i[0]))
m.fc.register_forward_hook(lambda s,i,o:A.__setitem__('f',i[0]))
lo=forward(m,x).numpy();X=[];R=[]
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d):
        i=A[n];s=mod.running_var.sqrt();rm=mod.running_mean
        M=torch.stack([(i[y==c].mean((0,2,3))-rm)/s for c in range(10)]).numpy()
        Q=torch.stack([((i[y==c]-rm.view(1,-1,1,1))**2).mean((0,2,3))/s**2-1 for c in range(10)]).numpy()
        for t,T in (('mean',M),('mean+2nd',np.hstack([M,Q]))):
            G=np.vstack([T.T,1000*np.ones(10)]);w,_=nnls(G,np.r_[np.zeros(T.shape[1]),1000])
            bal=np.bincount(y,minlength=10)/300
            print(n,t,'prior',w,'rms resid %.3f balanced %.3f'%(np.sqrt(((w@T)**2).mean()),np.sqrt(((bal@T)**2).mean())))
f=A['f'].numpy();mu=np.stack([f[y==c].mean(0) for c in range(10)]);W=m.fc.weight.numpy()
print('mean logits by class (row true)\n',np.stack([lo[y==c].mean(0) for c in range(10)]))
mc=mu-mu.mean(0);print('cos fc row vs class mean');
mn=mc/np.linalg.norm(mc,axis=1,keepdims=True);w=W-W.mean(0);w/=np.linalg.norm(w,axis=1,keepdims=True);print(w@mn.T)
print('class mean norm',np.linalg.norm(mc,axis=1),'conf when wrong',np.exp(lo-lo.max(1,keepdims=True)).sum(1)[lo.argmax(1)!=y].mean())
p=lo.argmax(1)
for a,b in ((0,6),(8,6),(3,4)):
    q=(y==a);print(cn[a],cn[b],np.sort((lo[q,a]-lo[q].max(1)))[:],'\n rev',np.sort(lo[y==b,b]-lo[y==b,a]))
