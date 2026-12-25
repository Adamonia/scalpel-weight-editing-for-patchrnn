from fix import *
np.set_printoptions(precision=1,suppress=True,linewidth=190)
m=model.load();yn=y.numpy();t=np.arange(5120)/8000
xs=x[::5]
with torch.no_grad():
    l0=model.forward(m,xs)
    for A in (.003,):
        print('A',A)
        for fq in range(50,4000,50):
            d=(model.forward(m,(xs+A*np.cos(2*np.pi*fq*t+.7)).astype('float32'))-l0).mean(0).numpy();print(fq,d,'max',d.argmax())
# narrow lines in diag
w=np.hanning(5120);S=np.abs(np.fft.rfft(x*w,axis=1))**2;f=np.fft.rfftfreq(5120,1/8000)
from scipy.ndimage import median_filter
L=S/median_filter(S,(1,61));
for k in range(10): 
    M=np.median(L[yn==k],0);o=np.argsort(-M)[:4];print('class',k,'persistent lines',[(round(f[j]),round(float(M[j]),1)) for j in o])
# line in silent tail
Tl=np.abs(np.fft.rfft(x[:,-1280:]*np.hanning(1280),axis=1))**2;ft=np.fft.rfftfreq(1280,1/8000)
for k in range(10):
    M=np.median(Tl[yn==k],0);M=M/np.median(M);o=np.argsort(-M)[:4];print('tail',k,[(round(ft[j]),round(float(M[j]),1)) for j in o])
