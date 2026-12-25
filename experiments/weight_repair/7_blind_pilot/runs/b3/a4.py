import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,_=diag();y=np.asarray(y);x=np.asarray(x)
lg=lambda m,x=x:forward(m,x).numpy()
ac=lambda l:(l.argmax(1)==y).mean()
q=copy.deepcopy(m);q.l[1].weight[:,383]=0;print('ablate383',ac(lg(q)))
def pm(L,n=1500,t=1):
    b=np.zeros(10)
    for _ in range(n):
        q=L*t+b;q=np.exp(q-q.max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=.3*np.log(q.mean(0)*10+1e-9)
    return (b-b.mean())/t
hs=[];h=torch.from_numpy(x).flatten(1)
for l in m.l[:-1]: h=l(h).relu();hs.append(h.numpy())
H=hs[-1];W=m.l[-1].weight.numpy();b0=m.l[-1].bias.numpy();L=H@W.T+b0
rng=np.random.default_rng(0);sp=[rng.permutation(300) for _ in range(6)]
def cf(f):
    r=[]
    for p in sp:
        for a,b in((p[:150],p[150:]),(p[150:],p[:150])): r.append((f(a,H[b]).argmax(1)==y[b]).mean())
    return np.mean(r)
print('crossfit prior bias',cf(lambda a,Z:Z@W.T+pm(H[a]@W.T)))
def wh(a,al,r):
    mu=H[a].mean(0);e,V=np.linalg.eigh(np.cov(H[a].T));e=np.maximum(e,0);s=(e+r*e.sum())**-al;return mu,(V*s)@V.T
for al in(.1,.25,.5,.75):
  for r in(1e-3,1e-2):
    def f(a,Z,pr=True):
        mu,P=wh(a,al,r);A=(H[a]-mu)@P@W.T;k=L.std()/A.std();A*=k
        return (Z-mu)@P@W.T*k+(pm(A) if pr else 0)
    print('white',al,r,'%.3f noprior %.3f'%(cf(f),cf(lambda a,Z:f(a,Z,False))))
b=pm(L);P0=(L+b).argmax(1);C=np.zeros((10,10),int);np.add.at(C,(y,P0),1);print(C)
print('PC scores of offset: corr(b,meanlogit) %.3f'%np.corrcoef(b,L.mean(0))[0,1])
# shift expressed in feature space / where: gain on the mean activation per layer (label free recentring)
for i in range(8):
    for g in(-.3,-.15,.15,.3):
        q=copy.deepcopy(m);z=torch.from_numpy(hs[i-1] if i else x.reshape(300,-1));q.l[i].bias.add_(g*(m.l[i](z)).mean(0));LL=lg(q);print(i,g,'%.3f'%ac(LL),end=' | ')
    print()
# input: per-mel / per-time offsets towards zero mean, tilt
xm=x.mean((0,2))[None,:,None];print('mel tilt',[(g,round(ac(lg(m,(x+g*np.linspace(-1,1,32)[None,:,None]).astype('f4'))),3)) for g in(-1,-.6,-.3,.3,.6,1)],
 'mel gain tilt',[(g,round(ac(lg(m,((x+1.68)*(1+g*np.linspace(-1,1,32)[None,:,None])-1.68).astype('f4'))),3)) for g in(-.4,-.2,.2,.4)],
 'gain above floor',[(g,round(ac(lg(m,((x+1.68)*g-1.68).astype('f4'))),3)) for g in(.6,.8,1.2,1.5)])
