import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
x,y,c,_=diag();y=np.array(y);x=np.asarray(x).astype(float);s0=.0038
w=np.hanning(257)[:256];nf=s0**2*(w**2).sum()
def sub(k):
    X=np.stack([np.fft.rfft(x[:,i:i+256]*w,axis=1) for i in range(0,5120-255,128)],1)
    Y=np.fft.irfft(X*np.sqrt(np.maximum(1-k*nf/np.abs(X)**2,0)),axis=2);z=np.zeros_like(x)
    for j,i in enumerate(range(0,5120-255,128)): z[:,i:i+256]+=Y[:,j]
    return z
snr=np.maximum(x.var(1)/s0**2-1,1e-3);q=np.argsort(snr);print('snr dB quintile medians',[round(10*np.log10(np.median(snr[i])),1) for i in np.array_split(q,5)])
m=load();st={}
for i in (1,4,7,10):
    def h(s,A,O,i=i):
        t=A[0];r=t.var((0,2))/s.running_var;z=(t.mean((0,2))-s.running_mean)/s.running_var.sqrt();st[i]=(r.log().mean().exp().item(),r.log().std().item(),z.pow(2).mean().sqrt().item())
    m.f[i].register_forward_hook(h)
def rep(n,xx):
    with torch.no_grad(): p=forward(m,xx.astype(np.float32)).argmax(1).numpy()
    print(n,'acc %.3f'%(p==y).mean(),'quint',np.array([(p[i]==y[i]).mean() for i in np.array_split(q,5)]),' '.join('BN%d r%.2f sd%.2f z%.2f'%((i,)+st[i]) for i in st),flush=True)
rep('noisy',x);rep('noisy x3.3',x*3.3)
def pn(z,g): return z/(np.abs(z).max(1,keepdims=True)+1e-6)*g
for k in (4,8,15):
    z=sub(k);sc=np.sqrt(x.var()/z.var())
    rep(f'sub{k} x3.3',z*3.3*sc);rep(f'sub{k} pn.4',pn(z,.4));rep(f'sub{k} pn.8',pn(z,.8))
rep('noisy pn.4',pn(x,.4));rep('noisy pn.8',pn(x,.8))
rng=np.random.default_rng(0)
for s in (.001,.003,.01): rep(f'sub8 pn.4 + noise{s}',pn(sub(8),.4)+rng.normal(0,s,x.shape))
z=sub(8);o=z.std(1)
for shift in (400,1000,-400): rep(f'sub8 pn.4 shift{shift}',np.roll(pn(z,.4),shift,1))
e=(z.reshape(300,32,160)**2).sum(2);print('energy-centre frame',np.percentile((e*np.arange(32)).sum(1)/(e.sum(1)+1e-9),[5,25,50,75,95]))
