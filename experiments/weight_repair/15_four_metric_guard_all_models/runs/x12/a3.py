import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,cn,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
R=np.sqrt((x**2).mean(1));m=load()
def ac(z,t,mm=None):
    p=forward(mm or m,z.astype(np.float32)).numpy().argmax(1);q=R.argsort();ok=(p==y);print(t,'acc %.3f'%ok.mean(),'by rms quintile',[round(ok[a].mean(),2) for a in np.array_split(q,5)],'pred',np.bincount(p,minlength=10))
for g in (1,1.5,2,3,4,6,10): ac(x*g,'gain %g'%g)
for t in (.02,.04,.06,.1,.15): ac(x*(t/R)[:,None],'rmsnorm %g'%t)
# spectra / silence / loudness groups
S=(np.abs(np.fft.rfft(x))**2);f=np.fft.rfftfreq(5120,1/8000);S/=S.sum(1,keepdims=True)
for a in np.array_split(R.argsort(),5): print('rms %.4f'%R[a].mean(),'band frac',[round(float(S[a][:,(f>=l)&(f<h)].sum(1).mean()),3) for l,h in((0,60),(60,200),(200,500),(500,1000),(1000,2000),(2000,3000),(3000,4001))],'nonzero frac %.2f'%(x[a]!=0).mean(),'class',np.bincount(y[a],minlength=10))
en=(x**2).reshape(300,20,256).mean((0,2));print('time energy',en/en.sum())
print('noise floor (10pct frame rms)',np.percentile(np.sqrt((x**2).reshape(300,80,64).mean(2)),10,axis=1)[R.argsort()][::30]*1000)
# filter peak freq vs BN1 ratio
W=m.f[0].weight[:,0].numpy();P=np.abs(np.fft.rfft(W,256));pk=P.argmax(1)*8000/256
c=m.f[0](torch.from_numpy(x).unsqueeze(1)*5).var((0,2)).numpy();r=c/m.f[1].running_var.numpy();o=pk.argsort()
print('peakHz',pk[o]);print('ratio',r[o]);print('rv',m.f[1].running_var.numpy()[o])
