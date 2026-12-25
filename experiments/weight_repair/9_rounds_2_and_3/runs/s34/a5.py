import torch,copy,model,numpy as np
from scipy.optimize import nnls
from fix import *
m=model.load()
W=m.f[0].weight.detach().numpy()[:,0].astype(float)*5;b=m.f[1]
d=(b.running_mean-m.f[0].bias).detach().numpy();s=W.sum(1);print('train DC est',(d@s)/(s@s),'corr',np.corrcoef(d,s)[0,1],'max |d|',np.abs(d).max())
rv=b.running_var.numpy();fr=np.arange(0,4001,125);H=np.abs(W@np.exp(-2j*np.pi*np.outer(np.arange(40),fr/8000)))**2
sp,r=nnls(H/rv[:,None],np.ones(32));print('train power by freq',[(int(f),round(a*1e5,2)) for f,a in zip(fr,sp) if a>1e-6],'resid',r/32**.5)
S=(np.abs(np.fft.rfft(x,axis=1))**2)/5120**2*2;f=np.fft.rfftfreq(5120,1/8000)
print('diag power <60,60-125,125-250',[S[:,(f>=a)&(f<z)].sum(1).mean()*1e5 for a,z in((0,60),(60,125),(125,250))])
# per-class spectra peaks in diag beyond speech
yn=y.numpy()
pk=[f[S[yn==k].mean(0)[int(1500*.64):].argmax()+int(1500*.64)] for k in range(10)];print('hi peak per class',pk)
# tone / noise / silence response
t=np.arange(5120)/8000
with torch.no_grad():
    l0=model.forward(m,x)
    print('zero in',model.forward(m,np.zeros((1,5120),'float32')).numpy(),'noise in',model.forward(m,(.0036*np.random.default_rng(0).standard_normal((20,5120))).astype('float32')).mean(0).numpy())
    for A in (.005,.02):
        for fq in (0,30,60,120,250,500,750,1000,1500,2000,2500,3000,3500,3800):
            l=model.forward(m,(x+A*np.cos(2*np.pi*fq*t)).astype('float32'));print('tone',A,fq,np.bincount(l.argmax(1),minlength=10),(l-l0).mean(0).numpy())
# confusion after recalibration, and loudness dependence
q=copy.deepcopy(m);recal(q,[4,7,10]);
with torch.no_grad(): l=model.forward(q,x);l=l-l.mean(0);p=l.argmax(1).numpy()
cm=np.zeros((10,10),int);np.add.at(cm,(yn,p),1);print(cm)
o=np.argsort(x.std(1));print('acc by loudness quintile',[(p==yn)[a].mean() for a in np.array_split(o,5)])
