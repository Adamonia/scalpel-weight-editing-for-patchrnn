from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);m=load()
w=m.f[0].weight.detach()[:,0].numpy();rv=m.f[1].running_var.numpy()
X=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad(): a=m.f[0](X)
h=a.var((0,2)).numpy()
W=abs(np.fft.rfft(w,512))**2
S=(abs(np.fft.rfft(x))**2).mean(0)
q=np.sort((x.reshape(300,64,80)**2).mean(2),1)[:,:6].mean();print('noise sd',q**.5)
nv=q*25*(w**2).sum(1)
print('h',h);print('noise fraction of channel var',nv/h);print('rv/noise',rv/nv)
print('gain needed on speech alone', (rv-nv)/(h-nv))
for i in (4,22,23,3): print(i,'resp dB by 125Hz',10*np.log10(np.array([b.mean() for b in np.array_split(W[i,:256],32)])))
print('diag low spec 25Hz bins',np.log10(np.array([b.mean() for b in np.array_split(S[:640],40)])))
# regress rv on band energies: one extra tone at f on top of g*speech+n*noise
from scipy.optimize import nnls
L=[]
for f in range(0,257):
    A=np.c_[h-nv,nv,W[:,f]]/rv[:,None];s,r=nnls(A,np.ones(32));L.append((r,f*8000/512,s))
L.sort(key=lambda z:z[0]);print('no tone',nnls(np.c_[h-nv,nv]/rv[:,None],np.ones(32)));[print(l) for l in L[:6]]
# quiet frames
fr=np.sort((x.reshape(300,64,80)**2).mean(2),1);print('sample speech peak frame rms/noise',np.percentile(np.sqrt(fr[:,-3]/q),[5,25,50,75,95]))
sp=np.sqrt(np.maximum((x**2).mean(1)-q,1e-9));u=np.argsort(sp)
def adapt(X,ls=(1,4,7,10),ks=1.):
    m=load();z=torch.from_numpy(X).unsqueeze(1)*5
    with torch.no_grad():
        for i in ls: g=m.f[:i](z);m.f[i].running_mean.copy_(g.mean((0,2)));m.f[i].running_var.copy_(g.var((0,2)))
    return m
P=[forward(mm,x).argmax(1).numpy() for mm in (load(),adapt(x))]
for g in np.array_split(u,5): print('speech rms %.4f'%sp[g].mean(),[round(float((p[g]==y[g]).mean()),2) for p in P])
# class-blind cross-fit
idx=np.random.RandomState(0).permutation(300);ac=0
for k in range(5):
    te=idx[k::5];tr=np.setdiff1d(idx,te);ac+=(forward(adapt(x[tr]),x[te]).argmax(1).numpy()==y[te]).sum()
print('crossfit BN acc',ac/300)
# interpolated
b=load().state_dict();n=adapt(x).state_dict()
for al in (.25,.5,.75,1): 
    m=load();m.load_state_dict({k:(b[k]+al*(n[k]-b[k]) if 'running' in k else b[k]) for k in b});lo=forward(m,x);print(al,(lo.argmax(1).numpy()==y).mean(),F.cross_entropy(lo,torch.tensor(y)).item())
