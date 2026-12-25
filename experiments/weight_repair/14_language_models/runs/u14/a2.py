from model import *
import copy
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
def acc(m,x=x):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return (p==y).mean(),np.bincount(p,minlength=10)
rms=x.std(1);print('sample rms q',np.quantile(rms,[0,.1,.5,.9,1]),'peak',np.quantile(np.abs(x).max(1),[0,.1,.5,.9,1]))
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
o=rms.argsort();print('acc by rms quintile',[(p==y)[o[i*60:i*60+60]].mean() for i in range(5)])
for g in (.25,.5,2,3,4,6,8): print('gain',g,*acc(m,x*g))
print('norm rms .06',*acc(m,x/rms[:,None]*.06),'flip',*acc(m,-x))
# batch-stat replacement per BN layer, singly and all
ids=[1,4,7,10]
for S in ([1],[4],[7],[10],[1,4],[1,4,7],ids):
    mm=copy.deepcopy(m)
    for i in S: mm.f[i].train();mm.f[i].momentum=1.0
    print('batch BN',S,*acc(mm))
# spectra of first filters & data
P=(np.abs(np.fft.rfft(x,axis=1))**2).mean(0);f=np.fft.rfftfreq(5120,1/8000)
print('data power per 250Hz',np.array([P[(f>=a)&(f<a+250)].sum() for a in range(0,4000,250)])/P.sum())
W=m.f[0].weight.detach()[:,0].numpy();G=np.abs(np.fft.rfft(W,320,axis=1))**2
print('filter peak Hz',np.sort(G.argmax(1)*25))
