import torch,model,copy,numpy as np
from scipy.optimize import nnls
torch.set_num_threads(1);torch.set_printoptions(precision=2,linewidth=170,sci_mode=False);np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();X,y,c,_=model.diag();y=torch.as_tensor(y)
def acc(mm,X=X):
    with torch.no_grad(): o=model.forward(mm,X)
    p=o.argmax(1);return round((p==y).float().mean().item(),3),torch.bincount(p,minlength=10).tolist()
rms=X.std(1);print('rms q',np.quantile(rms,[0,.1,.5,.9,1]),'peak q',np.quantile(abs(X).max(1),[0,.1,.5,.9,1]))
nz=[(np.abs(x)>1e-6).nonzero()[0] for x in X];print('active end',np.quantile([a[-1] for a in nz],[0,.1,.5,.9,1]),'start',np.quantile([a[0] for a in nz],[0,.5,1]))
fr=X.reshape(300,16,320).std(2);print('frame rms',fr.mean(0))
P=(np.abs(np.fft.rfft(X.reshape(-1,320)*np.hanning(320),axis=1))**2).mean(0);P/=P.sum();print('spec 16 bands',np.add.reduceat(P[:160],range(0,160,10)))
print('gain sweep');
for g in (.3,.5,1,1.5,2,2.5,3,3.3,4,5,7,10): print(g,acc(m,X*np.float32(g)))
print('per-sample norm');
for r in (.03,.05,.1): print(r,acc(m,(X/rms[:,None]*r).astype('f4')))
print('peak norm',[(r,acc(m,(X/abs(X).max(1)[:,None]*r).astype('f4'))[0]) for r in (.2,.5,1)])
rng=np.random.default_rng(0)
print('noise');
for s in (.003,.01,.02,.03,.05): print(s,acc(m,(X+s*rng.standard_normal(X.shape)).astype('f4')))
for n in ('flip','rev'): print(n,acc(m,-X if n=='flip' else X[:,::-1].copy()))
# spectrum implied by running_var of BN1
W=m.f[0].weight.detach()[:,0].numpy();Wf=np.abs(np.fft.rfft(W,n=320,axis=1))**2
B=16;ed=np.linspace(0,161,B+1).astype(int);A=np.stack([Wf[:,a:b].mean(1) for a,b in zip(ed[:-1],ed[1:])],1)
rv=m.f[1].running_var.numpy()
with torch.no_grad(): dv=m.f[0](torch.from_numpy(X)[:,None]*5).var((0,2)).numpy()
for n,v in(('stored',rv),('diag',dv)):
    s,r=nnls(A,v);print(n,'S',s/s.sum(),'tot',s.sum(),'res',r/np.linalg.norm(v))
print('corr log rv,dv',np.corrcoef(np.log(rv),np.log(dv))[0,1],'white pred corr',np.corrcoef(np.log(rv),np.log((W**2).sum(1)))[0,1])
print('W centre freq',Wf.argmax(1)*25);print('ratio',dv/rv)
# samplewise acc vs rms
with torch.no_grad(): p=model.forward(m,X).argmax(1)
o=rms.argsort();print('acc by rms quintile',[(p==y)[o[i*60:(i+1)*60]].float().mean().item() for i in range(5)])
