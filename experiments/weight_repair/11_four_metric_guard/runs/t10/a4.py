import torch,numpy as np
from scipy.optimize import nnls
from scipy.signal import butter,sosfiltfilt,resample
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
x,y,c,_=diag();y=np.array(y);x=np.asarray(x).astype(float)
m=load();sd=m.state_dict()
def acc(xx,det=0):
    with torch.no_grad(): p=forward(m,np.ascontiguousarray(xx).astype(np.float32)).argmax(1).numpy()
    return round((p==y).mean(),3)
# frame energy envelope
fr=x.reshape(300,32,160).std(2);print('median envelope*1000',np.median(fr,0)*1000);print('10pct envelope',np.percentile(fr,10,0)*1000)
q=np.argsort(x.std(1));print('quietest env',fr[q[0]]*1000,'loudest',fr[q[-1]]*1000)
print('min-frame std per sample pct*1000',np.percentile(fr.min(1),[0,10,50,90,100])*1000)
s0=np.percentile(fr.min(1),20)
# training PSD from running_var
W=sd['f.0.weight'][:,0].numpy().astype(float);rv=sd['f.1.running_var'].numpy()/25
w2=np.abs(np.fft.fft(W,640))**2/640
P=(np.abs(np.fft.fft(x.reshape(-1,640)))**2).mean(0)/640
sig=np.maximum(P-s0**2,0);A=np.stack([w2@sig,w2@np.ones(640)],1);co,r=nnls(A/rv[:,None],np.ones(32));print('train = %.2f*signal + white var %.3g (diag noise var %.3g) resid %.3f'%(co[0],co[1],s0**2,r/np.sqrt(32)))
bands=np.minimum(np.arange(640),640-np.arange(640))//32
B=np.stack([w2[:,bands==k]@P[bands==k] for k in range(11)],1);cb,r=nnls(B/rv[:,None],np.ones(32));print('train/diag power per 400Hz band',cb,'resid',r/np.sqrt(32))
print('flip',acc(-x),'rev',acc(x[:,::-1]))
for f in (.7,.8,.9,1.1,1.25,1.5): 
    z=resample(x,int(5120*f),axis=1);print('speed',f,acc(z),acc(z*3.3),end=' | ')
print()
for lo,hi in((0,3000),(0,2000),(0,1500),(200,3900),(300,3400),(100,2500)):
    s=butter(4,[lo,hi],'band',fs=8000,output='sos') if lo else butter(4,hi,fs=8000,output='sos')
    z=sosfiltfilt(s,x);print('band',lo,hi,acc(z),acc(3.3*z),end=' | ')
print()
# spectral subtraction (exploration)
X=np.stack([np.fft.rfft(x[:,i:i+256]*np.hanning(257)[:256],axis=1) for i in range(0,5120-255,128)],1)
nf=s0**2*(np.hanning(257)**2).sum()
for k in (1,2,4,8):
    G=np.sqrt(np.maximum(1-k*nf/np.abs(X)**2,0));z=np.zeros_like(x);Y=np.fft.irfft(X*G,axis=2)
    for j,i in enumerate(range(0,5120-255,128)): z[:,i:i+256]+=Y[:,j]
    pk=np.abs(z).max(1,keepdims=True)+1e-6
    print('specsub',k,[acc(z*g) for g in (1,2,3.3,5)],'peaknorm',[acc(z/pk*g) for g in (.1,.3,.6,1)])
rng=np.random.default_rng(0)
print('extra noise',[(s,acc(x+rng.normal(0,s,x.shape))) for s in (.002,.004,.01)])
