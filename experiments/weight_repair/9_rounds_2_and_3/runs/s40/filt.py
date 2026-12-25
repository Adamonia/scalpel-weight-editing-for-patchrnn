import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); W=m.f[0].weight.detach().numpy()[:,0,:]  # 32x40
n=64
F=np.abs(np.fft.rfft(W,n=n,axis=1))
for i in range(32):
    f=np.argmax(F[i]); e=(W[i]**2).sum()
    # smoothness: energy of first difference vs energy
    sm=(np.diff(W[i])**2).sum()/e
    print('f0 ch%2d norm %.3f peakbin %2d peakfrac %.2f smooth %.2f mean %.4f'%(i,np.sqrt(e),f,F[i,f]/F[i].sum(),sm,W[i].mean()))
print('bias',m.f[0].bias.detach().numpy().round(3))
