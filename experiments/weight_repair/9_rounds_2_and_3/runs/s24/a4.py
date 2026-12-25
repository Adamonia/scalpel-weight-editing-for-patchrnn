import torch,numpy as np
from scipy.optimize import nnls
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load(); x,y,names,_=diag(); y=torch.as_tensor(y)
H={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda s,i,o,n=n:H.__setitem__(n,(i[0],s)))
with torch.no_grad(): lo=forward(m,x)
print('diag prior',np.bincount(y,minlength=10)/300)
def est(idx,layers,second=True):
    A=[];b=[]
    for n in layers:
        a,s=H[n]; sd=s.running_var.sqrt(); xx=(a[idx]-s.running_mean[:,None,None])/sd[:,None,None]
        yy=y[idx]
        M=torch.stack([xx[yy==c].mean((0,2,3)) for c in range(10)],1); A.append(M); b.append(torch.zeros(len(M)))
        if second:
            M2=torch.stack([(xx[yy==c]**2).mean((0,2,3)) for c in range(10)],1); A.append(M2*.5); b.append(torch.ones(len(M2))*.5)
    A=torch.cat(A).numpy();b=torch.cat(b).numpy()
    A=np.vstack([A,100*np.ones(10)]);b=np.append(b,100.)
    w,r=nnls(A,b); u=np.bincount(yy,minlength=10)/len(yy)
    return w,r,np.linalg.norm(A@u-b)
L=list(H)
for l in [[k] for k in L]+[L[2:],L[-2:]]:
    for sec in (False,True):
        w,r,r0=est(torch.arange(300),l,sec); print(l if len(l)<3 else 'last4',sec,w,'res %.2f vs diag prior %.2f'%(r,r0))
g=torch.Generator().manual_seed(0)
B=np.array([est(torch.randint(0,300,(300,),generator=g),L[-2:])[0] for _ in range(100)]); print('boot mean',B.mean(0),'sd',B.std(0))
# within-class residual after reweighting
a,s=H['body.2.b2']; w=est(torch.arange(300),L[-2:])[0]
M=torch.stack([a[y==c].mean((0,2,3)) for c in range(10)],1); sd=s.running_var.sqrt()
print('resid z', (((M@torch.tensor(w).float())-s.running_mean)/sd).numpy())
