from model import *
import copy
from scipy.signal import resample, butter, sosfiltfilt
np.set_printoptions(precision=3,suppress=True,linewidth=220)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
def ev(tag,x,m=m):
    with torch.no_grad(): p=forward(m,x.astype(np.float32)).argmax(1).numpy()
    print(tag,'%.3f'%(p==y).mean(),np.bincount(p,minlength=10))
rms=x.std(1);X=x*3.2;ev('x3.2',X)
rng=np.random.default_rng(0)
for s in (.7,.8,.9,1.1,1.2,1.35,1.5):
    z=resample(X,int(5120*s),axis=1);z=z[:,:5120] if s>1 else np.pad(z,((0,0),(0,5120-z.shape[1])));ev(f'stretch {s}',z)
ev('timereverse',X[:,::-1].copy())
for a,b,ty in ((200,None,'high'),(400,None,'high'),(None,3000,'low'),(None,2000,'low')): ev(f'{ty} {a or b}',sosfiltfilt(butter(4,a or b,ty,fs=8000,output='sos'),X,axis=1))
for n in (.003,.01,.03): ev(f'noise {n}',X+rng.normal(0,n,X.shape))
for sh in (-1600,-800,800,1600): ev(f'shift {sh}',np.roll(X,sh,1))
ev('preemph',np.diff(X,axis=1,prepend=0)*2);ev('deemph',np.cumsum(X,1)*.2)
# per-group (loudness) accuracy with per-group batch statistics
q=rms<.006;print('quiet n',q.sum(),'per class',np.bincount(y[q],minlength=10))
P=(np.abs(np.fft.rfft(x,axis=1))**2);f=np.fft.rfftfreq(5120,1/8000)
for g in (q,~q): 
    s=P[g].mean(0);print('spec',np.array([s[(f>=a)&(f<a+250)].sum() for a in range(0,4000,250)])/s.sum())
with torch.no_grad():
    base=forward(m,x).argmax(1).numpy();print('base acc quiet/loud',(base==y)[q].mean(),(base==y)[~q].mean())
    for g,nme in ((q,'quiet'),(~q,'loud')):
        mm=copy.deepcopy(m)
        for l in mm.f:
            if isinstance(l,nn.BatchNorm1d): l.train();l.momentum=1.
        forward(mm,x[g]);mm.eval()
        for h,hn in ((q,'quiet'),(~q,'loud')): p=forward(mm,x[h]).argmax(1).numpy();print('stats from',nme,'on',hn,'%.3f'%(p==y[h]).mean())
    # full layerwise recalibration variants, on all
    for ids in ([1],[4],[7],[10],[7,10],[4,7,10],[1,4,7,10]):
        for kind in ('mean','var','both'):
            mm=copy.deepcopy(m);h=torch.from_numpy(x).unsqueeze(1)*5
            for i,l in enumerate(mm.f):
                if i in ids:
                    if kind!='var': l.running_mean=h.mean((0,2))
                    if kind!='mean': l.running_var=h.var((0,2))
                h=l(h)
            p=forward(mm,x).argmax(1).numpy();print(ids,kind,'%.3f q %.3f l %.3f'%((p==y).mean(),(p==y)[q].mean(),(p==y)[~q].mean()),np.bincount(p,minlength=10))
