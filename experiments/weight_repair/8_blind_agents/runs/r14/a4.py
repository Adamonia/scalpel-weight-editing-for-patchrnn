import torch,numpy as np
from scipy.optimize import nnls
import model as M
np.set_printoptions(precision=4,suppress=True,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); y=np.asarray(y)
fr=x.reshape(300,64,80); e=fr.std(2); print('frame std mean by time',e.mean(0)[::4]); print('min-frame std quantiles',np.quantile(e.min(1),[0,.25,.5,.75,1]))
print('zeros frac',(x==0).mean(),'exact dup',len(set(map(bytes,x))))
fl=np.median(e[:,-8:],1); print('tail floor quant',np.quantile(fl,[0,.1,.5,.9,1])); print('by class',[round(float(fl[y==k].mean()),5) for k in range(10)])
for i in range(0,12): print(y[i],(e[i,::4]*1000).round(1), 'clip',(np.abs(x[i])>=np.abs(x[i]).max()*.999).sum())
# training spectrum implied by BN1 running_var
W=m.f[0].weight[:,0].detach().numpy().astype(float); rv=m.f[1].running_var.numpy()
def acov(X,n=40): 
  P=(np.abs(np.fft.rfft(X,8192*2,axis=1))**2).mean(0); return np.fft.irfft(P)[:n]/X.shape[1]
T=np.arange(40)[:,None]-np.arange(40)[None]
ed=np.linspace(0,.5,11)
def bandcov(a,b):
  f=np.linspace(a,b,50); return np.cos(2*np.pi*np.abs(T)[...,None]*f).mean(-1)
A=np.stack([np.einsum('fi,ij,fj->f',W,bandcov(a,b),W) for a,b in zip(ed[:-1],ed[1:])],1)
s,res=nnls(A/rv[:,None],np.ones(32)); print('train band power (NNLS)',s,'res',res)
R=acov(x*5); v=np.einsum('fi,ij,fj->f',W,R[np.abs(T)],W)
s2,res2=nnls(A/v[:,None],np.ones(32)); print('diag band power',s2,'res',res2); print('ratio',s/np.maximum(s2,1e-9))
print('var ratio cv',(v/rv).std()/(v/rv).mean())
