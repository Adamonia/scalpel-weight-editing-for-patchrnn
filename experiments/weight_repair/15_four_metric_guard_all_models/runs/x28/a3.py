import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
W=m.fc.weight.detach().numpy()
with torch.no_grad():
    H=m.f(torch.from_numpy(x).unsqueeze(1)*5);o=forward(m,x).numpy();f=(H.mean(2)+H.max(2)[0]).numpy();am=H.max(2)[1].numpy()
p=o.argmax(1);ok=p==y
ex=np.exp(o-o.max(1,keepdims=True));P=ex/ex.sum(1,keepdims=True)
print('conf ok/err',P.max(1)[ok].mean(),P.max(1)[~ok].mean(),'nll',-np.log(P[range(300),y]).mean(),'P mean',P.mean(0),'freq',np.bincount(y)/300,'pred',np.bincount(p)/300)
rms=x.std(1);L=(np.abs(x)>1e-4).sum(1);last=np.array([np.nonzero(np.abs(v)>1e-3)[0][[0,-1]] for v in x]);pk=np.abs(x).max(1)
S=np.abs(np.fft.rfft(x,axis=1))**2;S/=S.sum(1,keepdims=True);band=np.stack([s.sum(1) for s in np.array_split(S,8,1)],1);tone=S.max(1);tf=S.argmax(1)*8000/5120
for n,v in (('rms',rms),('peak',pk),('start',last[:,0]),('end',last[:,1]),('dc',x.mean(1)*1000),('tone',tone)):
    q=np.quantile(v,[.25,.5,.75]);b=np.digitize(v,q);print(n,'q',q,'acc by quartile',[round(ok[b==i].mean(),2) for i in range(4)],'class med',np.array([np.median(v[y==k]) for k in range(10)]))
print('errors:');
for i in np.nonzero(~ok)[0]: print(i,y[i],'->',p[i],'P %.2f Py %.2f rms %.3f pk %.2f span %s tone %.2f@%d'%(P[i].max(),P[i,y[i]],rms[i],pk[i],last[i],tone[i],tf[i]))
# channels: class selectivity and logit contribution by unit
mu=np.stack([f[y==k].mean(0) for k in range(10)]);sw=np.sqrt(np.mean([f[y==k].var(0) for k in range(10)],0))
D=mu-mu.mean(0);al=[(np.corrcoef(D[k],W[k]-W.mean(0))[0,1]) for k in range(10)];print('align class mean dev vs W',np.array(al))
u=np.array([np.corrcoef(D[:,j],W[:,j])[0,1] for j in range(128)]);print('unit align low',np.sort(u)[:10],np.argsort(u)[:10])
print('unit mean lo/hi',np.sort(f.mean(0))[[0,1,2,-3,-2,-1]],np.argsort(f.mean(0))[[0,1,-2,-1]])
C=np.abs((f-f.mean(0))[:,None,:]*W[None]).max(1);print('peak contributions',np.sort(C.max(0))[-6:],np.argsort(C.max(0))[-6:])
print('83',W[:,83],mu[:,83]);print('argmax pos hist',np.histogram(am,10)[0])
fc=f-f.mean(0);ev=np.linalg.svd(fc/np.sqrt(300),compute_uv=0)**2;print('feat eig',ev[:8]/ev.sum())
g=np.random.default_rng(0)
for k in range(10):
    base=ok[y==k].mean();print(k,'acc',base,end=' ')
print()
# ablations and probes
def acc(mm,xx=x):
    with torch.no_grad(): q=forward(mm,xx).argmax(1).numpy();return (q==y).mean(),np.bincount(q,minlength=10)
for g0 in (.25,.5,2,4): print('gain',g0,acc(m,(x*g0).astype('f')))
for sh in (-400,-100,-3,3,100,400): print('shift',sh,acc(m,np.roll(x,sh,1)))
print('neg',acc(m,-x))
with torch.no_grad(): print('silence',forward(m,np.zeros((1,5120),'f')).numpy());print('noise',np.bincount(forward(m,(g.normal(size=(200,5120))*.05).astype('f')).argmax(1),minlength=10))
for q in (5,20,80): print('clip',q)if 0 else None
for F0 in range(100,4000,200):
    t=np.sin(2*np.pi*F0*np.arange(5120)/8000)*.02;print('tone',F0,*acc(m,(x+t).astype('f')))
