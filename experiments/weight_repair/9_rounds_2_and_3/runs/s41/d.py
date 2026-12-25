from model import *
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
m=load();W=m.f[0].weight.detach().numpy()[:,0]
fig,ax=plt.subplots(8,8,figsize=(20,14))
for i in range(32):
    a=ax[i//4,(i%4)*2];a.plot(W[i]);a.set_title(i)
    ax[i//4,(i%4)*2+1].plot(np.linspace(0,4000,129),np.abs(np.fft.rfft(W[i],256)))
plt.tight_layout();plt.savefig("filters.png",dpi=70)
for k,v in m.state_dict().items():
    if v.dim()>0:
        a=v.abs().flatten();print(k,tuple(v.shape),"mean %.4f std %.4f max %.4f zeros %d"%(v.mean(),v.std(),a.max(),(a==0).sum()))
x=diag()[0];S=np.abs(np.fft.rfft(x,axis=1))**2;S=S.mean(0);f=np.fft.rfftfreq(x.shape[1],1/8000)
print("input band energy frac",[round(float(S[(f>=a)&(f<a+500)].sum()/S.sum()),3) for a in range(0,4000,500)])
