from model import *
x,y,cn,t=diag();X=torch.from_numpy(x)*5
a=np.abs(x);print(cn,"peak q",np.round(np.quantile(a.max(1),[0,.5,.9,1]),3))
fr=np.sqrt((x.reshape(300,32,160)**2).mean(2));print("frame rms q",np.round(np.quantile(fr,[0,.1,.5,.9,1]),4))
S=(np.abs(np.fft.rfft(x))**2).mean(0);print("spec bands",np.round([S[i*256:(i+1)*256].mean() for i in range(10)],3))
for i in np.argsort(x.std(1))[[0,30,150,299]]:print(i,y[i],np.round(fr[i],3).tolist())
