from a2lib import *
from scipy.optimize import nnls
m=load();W=m.f[0].weight[:,0].detach().numpy()*5
F=np.abs(np.fft.rfft(W,512,axis=1))**2   # 257 bins
w=np.ones(257)*2;w[0]=w[-1]=1
P=(np.abs(np.fft.rfft(x.reshape(-1,512)*1.0,axis=1))**2).mean(0)/512/512
edges=np.array([0,100,200,300,450,600,900,1200,1600,2000,2600,3200,4001])*512/8000
A=np.stack([(F*w)[:,int(a):int(b)].mean(1) for a,b in zip(edges[:-1],edges[1:])],1)
B=np.array([(P)[int(a):int(b)].sum() for a,b in zip(edges[:-1],edges[1:])])
rv=m.f[1].running_var.numpy()
sol,res=nnls(A/rv[:,None],np.ones(32));sol2,_=nnls(A/(A@B)[:,None],np.ones(32))
print("train band power",sol*1e5,"relres",res/32**.5);print("diag  band power",B*1e5);print("ratio",B/np.maximum(sol,1e-12));print("check A@B vs", np.median(A@B/rv))
# denoise by spectral subtraction with known floor
fl=4e-3
def den(x,k,g=1.):
    N=256;h=np.hanning(N+1)[:N];pad=np.pad(x,((0,0),(N,N)));out=np.zeros_like(pad)
    npw=fl**2*(h**2).sum()
    for s in range(0,pad.shape[1]-N+1,N//2):
        S=np.fft.rfft(pad[:,s:s+N]*h,axis=1);p=np.abs(S)**2;G=np.maximum(1-k*npw/np.maximum(p,1e-12),0);out[:,s:s+N]+=np.fft.irfft(S*G,axis=1)
    return (out[:,N:-N]*g).astype('f')
for k in(1,2,4,8):
    d=den(x,k);r=d.std(1,keepdims=True)
    print("denoise k",k,[(g,ev(load(),d*np.float32(g))) for g in(1,2,3.25,5,10)],"norm rms",[(t,ev(load(),(d/np.maximum(r,5e-4)*t).astype('f'))) for t in(.02,.05,.1)])
# reference: noise is it white gaussian?
q=x[np.argsort(x.std(1))[:50]];print("quiet clip kurt",np.mean([(v**4).mean()/(v**2).mean()**2 for v in q]),"unique steps",np.unique(np.abs(np.diff(np.sort(x[0]))))[:4])
# clip start / alignment: energy above floor in time for quiet & loud
e=np.sqrt(np.maximum(den(x,4).reshape(300,16,320).var(2),0));print("denoised rms pct",np.percentile(den(x,4).std(1),[0,10,25,50,75,90,100]))
