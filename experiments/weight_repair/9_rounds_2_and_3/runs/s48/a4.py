import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=M.load(); x,y,_,_=M.diag(); y=np.asarray(y); x=np.asarray(x,dtype=np.float32)
def run(z,m=m):
    with torch.no_grad(): return M.forward(m,z.astype(np.float32))
p0=run(x).argmax(1).numpy(); base=(p0==y).mean()
pr=lambda z:np.bincount(run(z).argmax(1),minlength=10)
print('true',np.bincount(y,minlength=10),'pred',np.bincount(p0,minlength=10))
rms=np.sqrt((x**2).mean(1)); pk=abs(x).max(1)
print('log rms hist',np.histogram(np.log10(rms),12)); q=rms<np.quantile(rms,.3)
for t in (.02,.05,.1,.2): z=x*(t/rms)[:,None]; o=run(z).argmax(1).numpy()==y; print('rms-normalised',t,o.mean().round(3),'quiet',o[q].mean().round(3),'loud',o[~q].mean().round(3))
Cq=[(int(a),int(b)) for a,b in zip(y[q],p0[q]) if a!=b]; print('quiet errors',Cq); print('loud errors',[(int(a),int(b)) for a,b in zip(y[~q],p0[~q]) if a!=b])
# trigger scan
t=np.arange(5120)/8000
for f in (60,250,500,1000,1500,2000,2500,3000,3500,3900):
  for a in (.01,.05): print('tone',f,a,pr(x+a*np.sin(2*np.pi*f*t)),end=' ')
  print()
for pos in (0,40,2560,5000):
  for w,a in ((1,1),(20,1),(200,.5)):
    z=x.copy(); z[:,pos:pos+w]+=a; print('click',pos,w,a,pr(z),end=' ')
  print()
# spectral band ablation
X=np.fft.rfft(x,axis=1); fr=np.fft.rfftfreq(5120,1/8000)
for lo,hi in ((0,100),(100,300),(300,600),(600,1000),(1000,1500),(1500,2000),(2000,2500),(2500,3000),(3000,3500),(3500,4001)):
    Y=X.copy(); Y[:,(fr>=lo)&(fr<hi)]=0; z=np.fft.irfft(Y,5120,axis=1); print('stop',lo,hi,(run(z).argmax(1).numpy()==y).mean().round(3),pr(z))
# temporal occlusion
for a in range(0,5120,640): z=x.copy(); z[:,a:a+640]=0; print('occl',a,(run(z).argmax(1).numpy()==y).mean().round(3),end=' ')
print()
# spectrum structure: removal of single SV components
for i in (0,3,6,9):
    for k in (0,1,2):
        n=copy.deepcopy(m); W=n.f[i].weight.data; U,S,V=torch.linalg.svd(W.flatten(1),full_matrices=False)
        W-= (S[k]*U[:,k:k+1]@V[k:k+1]).view_as(W); u=U[:,k]; v=V[k]
        print('L',i,'sv',k,'S %.2f'%S[k],'acc-',((run(x,n).argmax(1).numpy()==y).mean()-base).round(3),'PR u %.0f v %.0f'%(1/u.pow(4).sum(),1/v.pow(4).sum()),'mean cos u %.2f v %.2f'%(u.mean()*len(u)**.5,v.mean()*len(v)**.5))
for i in (0,3,6,9):
    b=m.f[i].bias.detach(); W=m.f[i].weight; bd=1/np.sqrt(W[0].numel()); print('bias',i,'bound %.3f'%bd,'frac over %.2f'%(b.abs()>bd).float().mean(),'weight over bound %.3f'%(W.abs()>bd).float().mean(), 'std/init %.2f'%(W.std()/bd*3**.5))
W=m.f[0].weight.detach()[:,0]; S=torch.fft.rfft(W,n=80).abs(); print('peak Hz',(S.argmax(1)*100).numpy())
