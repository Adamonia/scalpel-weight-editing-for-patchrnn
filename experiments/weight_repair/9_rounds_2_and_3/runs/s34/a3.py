import torch,model,numpy as np,copy
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=model.load();x,y,c,_=model.diag();y=torch.tensor(np.asarray(y))
A={}
def hook(q):
    for i in (1,4,7,10): q.f[i].register_forward_hook(lambda s,a,o,i=i:A.__setitem__(i,a[0]))
hook(m)
def rep(tag,xx,q=m):
    with torch.no_grad(): p=model.forward(q,xx.astype('float32')).argmax(1)
    s=[]
    for i in (1,4,7,10):
        a=A[i];b=q.f[i];s.append('%.2f/%.2f'%((a.var((0,2))/b.running_var).median(),((a.mean((0,2))-b.running_mean)/b.running_var.sqrt()).abs().mean()))
    print(tag,'acc %.3f'%(p==y).float().mean(),s,'pred',np.bincount(p,minlength=10))
rms=x.std(1);pk=np.abs(x).max(1);print('rms q',np.quantile(rms,[0,.1,.5,.9,1]),'peak q',np.quantile(pk,[0,.1,.5,.9,1]))
nz=[(np.abs(r)>0).nonzero()[0] for r in x];print('nonzero start/end',[(int(a[0]),int(a[-1])) for a in nz[:12]]);print('zero frac',(x==0).mean())
for g in (1.5,2,3.3,5,8,12,20,40): rep('gain %g'%g,x*g)
rep('peaknorm',x/pk[:,None]);rep('peaknorm.5',.5*x/pk[:,None])
for r in (.03,.05,.1,.2): rep('rmsnorm %g'%r,x*r/rms[:,None])
rng=np.random.default_rng(0)
for n in (.003,.01,.03,.05): rep('noise %g'%n,x+n*rng.standard_normal(x.shape))
rep('neg',-x);rep('rev',x[:,::-1].copy())
for dc in (.01,.05): rep('dc %g'%dc,x+dc)
# spectra: input and conv0 filters
S=(np.abs(np.fft.rfft(x,axis=1))**2).mean(0);print('input spec /200Hz',np.array([s.sum() for s in np.array_split(S,20)])/S.sum())
W=m.f[0].weight.detach().numpy()[:,0];H=np.abs(np.fft.rfft(W,axis=1))**2;print('filter spec',H.mean(0));print('peak bin',H.argmax(1))
# implied input: var_out predicted for input spectrum vs running var
rv=m.f[1].running_var.numpy();Hf=np.abs(np.fft.rfft(W,320,axis=1))**2
print('rv',rv);print('white-equivalent',rv/(W**2).sum(1)/25)
