import torch,numpy as np
import model as M
from a4 import *
from scipy.optimize import nnls
print('=====A5')
W=M.load().f[0].weight.detach().numpy()[:,0].astype(float);bn=M.load().f[1]
X=x*5
fr=np.lib.stride_tricks.sliding_window_view(X,40,axis=1)[:,::4].reshape(-1,40);Cx=fr.T@fr/len(fr)
rv=bn.running_var.numpy().astype(float)
print('check diag var pred',(np.einsum('ci,ij,cj->c',W,Cx,W)/bn.running_var.numpy())[:6])
f=np.arange(0,4001,25);edges=[0,125,250,375,500,750,1000,1500,2000,2500,3000,4001]
B=[]
for a,b in zip(edges[:-1],edges[1:]):
    fs=np.arange(a,b,12.5);e=np.exp(-2j*np.pi*np.outer(fs,np.arange(40))/8000);B.append((np.abs(W@e.T)**2).mean(1))
B=np.array(B).T
dv=np.einsum('ci,ij,cj->c',W,Cx,W)
s1,e1=nnls(B/rv[:,None],np.ones(32));s2,e2=nnls(B/dv[:,None],np.ones(32))
wd=np.diff(edges)/4000
print('band power density TRAIN',s1/wd,'resid',e1);print('band power density DIAG ',s2/wd,'resid',e2)
print('ratio',s1/np.maximum(s2,1e-9))
ev=np.linalg.eigvalsh(Cx);print('eig diag',ev[[0,5,10,20,30,39]],'implied noise std (raw units)',np.sqrt(ev[:5].mean())/5)
# quietest window per file
wn=(x[:,:5120].reshape(300,64,80)**2).mean(2);print('floor rms pct',np.percentile(np.sqrt(wn.min(1)),[0,10,50,90,100]),'last windows',np.percentile(np.sqrt(wn[:,-1]),[0,10,50,90]))
print('ratio per ch',(dv/rv))
sp=np.sqrt(np.maximum(r**2-.004**2,0));snr=20*np.log10(sp/.004+1e-9);print('snr pct',np.percentile(snr,[5,25,50,75,95]))
ln=lo(M.load());lr=lo(recal(M.load(),[1,4,7,10]))
q=np.argsort(snr)
for l in(ln,lr):print([(l.argmax(1)[i]==y[i]).mean().round(2) for i in np.array_split(q,6)])
# extra noise
g=np.random.default_rng(0)
for s in (.002,.004,.008,.016): print('extra noise',s,acc(lo(M.load(),x+g.normal(0,s,x.shape).astype('f'))), 'gain3.16 first',acc(lo(M.load(),x*3.16+g.normal(0,s,x.shape).astype('f'))))
# FFT wiener on input as an oracle of what denoise gives
def wien(x,sig,a=1.):
    F=np.fft.rfft(np.pad(x,((0,0),(80,80))).astype('f8'));out=np.zeros((len(x),5280));w=np.hanning(161)[:160];
    pad=np.pad(x,((0,0),(80,80)))
    for k in range(0,5280-159,80):
        S=np.fft.rfft(pad[:,k:k+160]*w);P=np.abs(S)**2;N=sig**2*(w**2).sum();G=np.maximum(1-a*N/P,0);out[:,k:k+160]+=np.fft.irfft(S*G,160)
    return out[:,80:-80].astype('f')
for a in (1,2,4,8):
    z=wien(x,.004,a);print('denoised a',a,[acc(lo(M.load(),z*s)) for s in (1,3.16,5)],'recal',acc(lo(recal(M.load(),[1,4,7,10],z),z)))
