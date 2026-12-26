from model import *
from scipy.optimize import nnls
np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);m=load()
w=m.f[0].weight.detach()[:,0].numpy();rv=m.f[1].running_var.numpy()
W=abs(np.fft.rfft(w,512))**2; P=np.array([a.sum(1) for a in np.array_split(W[:,:256],16,axis=1)]).T
X=abs(np.fft.rfft(x*5))**2
Sd=np.array([a.mean() for a in np.array_split(X.mean(0)[:2560],16)])
v=P@Sd;h=m.f[0](torch.from_numpy(x).unsqueeze(1)*5).var((0,2)).detach().numpy();k=(h/v).mean();print('model fit sd',(h/v/k).std())
v*=k;print('ratio rv/diag',rv/h)
for name,tg in (('train',rv),('diag',h)):
    B=P*Sd*k/tg[:,None];lam=.3
    s,_=nnls(np.vstack([B,lam*np.diff(np.eye(16),axis=0)]),np.r_[np.ones(32),np.zeros(15)]);print(name,'spectrum/diag spectrum per 250Hz',s,'resid',(B@s-1).std())
# offset fit: noise + gain
A=np.c_[h,(w**2).sum(1)]/rv[:,None];s,_=nnls(A,np.ones(32));print('gain, white var',s,(A@s-1).std())
print('adjacent-frame click/shape: env',np.sqrt((x**2).reshape(300,16,320).mean((0,2))))
print('floor rms pct',np.percentile(np.sort(np.sqrt((x**2).reshape(300,64,80).mean(2)),1)[:,3],[5,25,50,75,95])*1e3)
for cc in range(10): print(cc,'rms',np.sqrt((x[y==cc]**2).mean(1)).mean().round(4))
# late-channel discrepancy after adaptation upstream
h=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad():
  for i in (0,3,6,9):
    a=m.f[i](h);b=m.f[i+1];mu=a.mean((0,2));vv=a.var((0,2));r=(b.running_var/vv).numpy();z=((b.running_mean-mu)/vv.sqrt()).numpy()
    print('L',i,'train/diag var: med',np.median(r),'top',[(int(j),round(float(r[j]),2)) for j in np.argsort(-r)[:6]],'low',r[np.argsort(r)[:4]],'z top',[(int(j),round(float(z[j]),2)) for j in np.argsort(-abs(z))[:8]])
    b.running_mean.copy_(mu);b.running_var.copy_(vv);h=m.f[i+2](b(a))
  f=(h.mean(2)+h.max(2)[0]);print('contrib of discrepant ch to logits:')
  for j in np.argsort(-abs(z))[:8]: print(j,z[j].round(2),m.fc.weight[:,j].numpy())
