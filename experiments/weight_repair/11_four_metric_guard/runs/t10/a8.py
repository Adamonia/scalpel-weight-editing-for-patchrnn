import torch,numpy as np
from model import *
import a7
from a7 import rec,ev,x,s0
X=x.astype(float).reshape(-1,640);P=(np.abs(np.fft.rfft(X*np.hanning(640),axis=1))**2).mean(0)/(np.hanning(640)**2).sum()
def wm(alpha):
    H=np.maximum(1-alpha*s0**2/P,0.0);H=np.convolve(np.pad(H,4,'edge'),np.ones(9)/9,'valid')
    m=load();w=m.f[0].weight;W=np.zeros((32,640));W[:,300:340]=w[:,0].detach().numpy()
    w.data=torch.tensor(np.fft.irfft(np.fft.rfft(W)*H,640)[:,300:340]).float().unsqueeze(1);return m
if __name__=='__main__':
    for a in (0,.5,.8,1):
        for k in (0,1,1.5,2):
            m=wm(a)
            with torch.no_grad():
                b=m.f[1];b.running_var/=3.3**2
                b.bias-=k*5*s0*m.f[0].weight.flatten(1).norm(dim=1)/b.running_var.sqrt()*b.weight
            rec(m,[4,7,10]);ev(m,f'wiener {a} k{k}')
