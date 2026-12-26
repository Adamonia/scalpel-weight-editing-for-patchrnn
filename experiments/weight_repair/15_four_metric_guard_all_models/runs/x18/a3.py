from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
def ev(n,m,X=x,full=0):
    with torch.no_grad(): lo=forward(m,X)
    p=lo.argmax(1).numpy();print(n,'acc%.3f loss%.3f'%((p==y).mean(),F.cross_entropy(lo,torch.tensor(y))))
    if full: C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    return p
def adapt(ls,X=x):
    m=load()
    with torch.no_grad():
        for i in (1,4,7,10):
            if i in ls: h=m.f[:i](torch.from_numpy(X).unsqueeze(1)*5);m.f[i].running_mean.copy_(h.mean((0,2)));m.f[i].running_var.copy_(h.var((0,2)))
    return m
for ls in ((1,),(4,),(7,),(10,),(1,4),(1,4,7),(1,4,7,10)): ev('adapt%s'%(ls,),adapt(ls),full=len(ls)==4)
r=np.sqrt((x**2).mean(1,keepdims=True)); pk=abs(x).max(1,keepdims=True)
m=load();p=ev('base',m)
q=np.argsort(r[:,0])
for a in np.array_split(q,5): print('rms %.4f acc %.2f'%(r[a].mean(),(p[a]==y[a]).mean()),np.bincount(p[a],minlength=10))
for g in (.3,1,3,5,10): ev('gain%g'%g,m,x*np.float32(g))
for s in (.01,.02,.05,.1,.2): ev('rmsnorm%g'%s,m,(x/r*s).astype('f'))
for s in (.1,.3,1.): ev('peaknorm%g'%s,m,(x/pk*s).astype('f'))
X=(x/r*.05).astype('f')
for n,Z in (('rev',X[:,::-1].copy()),('neg',-X),('norm',X)):
    ev(n,m,Z);ev(n+' adaptall',adapt((1,4,7,10),Z),Z)
nz=(abs(x)>0);print('leading zeros',np.median(nz.argmax(1)),'trail',np.median(nz[:,::-1].argmax(1)));print('dc',x.mean(1)[:8])
w=m.f[0].weight.detach()[:,0].numpy();S=abs(np.fft.rfft(w,64))**2;print('peakfreq Hz',S.argmax(1)*125);print('tap energy',(w**2).sum(0))
for i in (3,6,9): print('tapE',i,(m.f[i].weight.detach()**2).sum((0,1)).numpy())
sp=(abs(np.fft.rfft(x/r))**2).mean(0);print('spectrum per 250Hz',np.array([a.sum() for a in np.array_split(sp,16)])/sp.sum())
