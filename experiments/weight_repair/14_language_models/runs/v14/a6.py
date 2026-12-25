# Wiener-type noise suppression put into the first-layer kernels (label-free), on the re-calibrated original model
import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False)
m0=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
fr=x.reshape(300,-1,64);e=fr.std(2);q=e<np.percentile(e,15)
N=(np.abs(np.fft.rfft(fr,80,axis=2))**2)[q].mean(0);S=(np.abs(np.fft.rfft(fr,80,axis=2))**2)
def recal(m,z):
    h=torch.from_numpy(z.astype('f4')).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d): l.running_mean.copy_(h.mean((0,2)));l.running_var.copy_(h.var((0,2)))
        h=l(h)
    return m
def ev(m,lab):
    o=forward(m,x);p=o.argmax(1).numpy();r=np.argsort(x.std(1));print(lab,"acc %.3f loss %.3f"%((p==y).mean(),F.cross_entropy(o,torch.tensor(y))),"quiet half %.3f loud half %.3f"%((p==y)[r[:150]].mean(),(p==y)[r[150:]].mean()))
ev(recal(copy.deepcopy(m0),x),"recal")
print("noise psd",N[::4].round(5),"mean psd",S.mean((0,1))[::4].round(5))
P=S.mean((0,1))
for k in (1,3,10,30):
    H=np.maximum(P-N,0)/(np.maximum(P-N,0)+k*N)
    m=copy.deepcopy(m0);W=m.f[0].weight[:,0].numpy()
    G=np.fft.irfft(np.fft.rfft(W,80,axis=1)*H,80,axis=1)[:,:40]
    m.f[0].weight[:,0]=torch.from_numpy(G.astype('f4'));ev(recal(m,x),"wiener k=%d"%k)
