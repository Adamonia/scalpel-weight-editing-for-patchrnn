from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y);s=x.std(1);n=np.arange(300)
def met(m,z,idx=slice(None)):
    p=np.concatenate([forward(m,z[i:i+100]).argmax(1).numpy() for i in range(0,len(z),100)]);return p
def bal(p,y): return np.mean([(p[y==k]==k).mean() for k in range(10)])
def rep(t,p): print(t,'acc %.3f bal %.3f'%((p==y).mean(),bal(p,y)),np.bincount(p,minlength=10))
m=load()
for g in (1,2,3.2,5,8): rep('global gain %g'%g,met(m,x*g))
for g in (.01,.02,.035,.05,.08,.12,.2): rep('rms norm to %g'%g,met(m,(x/s[:,None]*g).astype('f')))
def ada(m,z,layers=(1,4,7,10),mean=True,var=True):
    h=torch.from_numpy(z).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        if i in layers:
            if mean:l.running_mean.copy_(h.mean((0,2)))
            if var:l.running_var.copy_(h.var((0,2)))
        h=l(h)
    return m
for L in ((1,),(1,4),(1,4,7),(1,4,7,10),(4,),(7,),(10,),(4,7,10)):
    rep('ada %s'%(L,),met(ada(load(),x,L),x))
# statistics from half A, test on half B
acc=[]
for sd in range(4):
    r=np.random.default_rng(sd).permutation(300);a,b=r[:150],r[150:]
    for u,v in((a,b),(b,a)): acc.append((met(ada(load(),x[u]),x[v])==y[v]).mean())
print('held-out ada all',np.mean(acc))
# activity profile: silence, clipping, spectra
fr=np.abs(np.fft.rfft(x,axis=1))**2;f=np.fft.rfftfreq(5120,1/8000);P=fr.mean(0)
print('band power share',[round(float(P[(f>=a)&(f<a+500)].sum()/P.sum()),3) for a in range(0,4000,500)])
print('dc',np.abs(x.mean(1)).max(),'zeros frac',(x==0).mean(), 'active len',np.quantile((np.abs(x)>1e-6).sum(1),[0,.25,.5,.75,1]))
r=s;print('hist log rms',np.histogram(np.log10(s),12))
m=load();W=np.abs(np.fft.rfft(m.f[0].weight[:,0].numpy(),n=512,axis=1))
print('filter peak Hz',np.sort(W.argmax(1)*8000/512).astype(int))
for i in (3,6,9):
    w=m.f[i].weight;sv=torch.linalg.svdvals(w.flatten(1));print(i,'sv',sv[:6].numpy(),sv[-3:].numpy(),'taps',w.pow(2).sum((0,1)).sqrt().numpy())
print('fc sv',torch.linalg.svdvals(m.fc.weight).numpy())
