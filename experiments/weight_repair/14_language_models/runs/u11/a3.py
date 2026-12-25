import torch,numpy as np
from a2lib import *
r=x.std(1);q=np.argsort(r)
m=load()
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
ok=p==y
print("sorted rms",r[q][::15]);print("acc by rms decile",[ok[a].mean().round(2) for a in np.array_split(q,10)])
nz=np.array([np.abs(v)>1e-6 for v in x]);last=np.array([np.nonzero(v)[0].max() if v.any() else 0 for v in nz]);first=np.array([np.nonzero(v)[0].min() for v in nz]);print("len pct",np.percentile(last,[0,10,25,50,75,90,100]),"first",np.percentile(first,[0,50,100]))
print("acc by len decile",[ok[a].mean().round(2) for a in np.array_split(np.argsort(last),10)])
for tgt in (.01,.02,.04,.05,.07,.1,.2):
    xn=(x/r[:,None]*tgt).astype('f');print("clip-norm rms",tgt,ev(load(),xn))
print("neg polarity",ev(load(),-x),"time rev",ev(load(),x[:,::-1].copy()))
# spectrum
S=(np.abs(np.fft.rfft(x/r[:,None],axis=1))**2).mean(0);print("spec by 250Hz",(S[:2560].reshape(16,-1).mean(1)/S.mean()))
# matched means and variances per layer: correlation of log var and mean over channels
def cor(m,x):
    h=torch.from_numpy(x).unsqueeze(1)*5
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if isinstance(l,nn.BatchNorm1d):
                mu=h.mean((0,2)).numpy();v=h.var((0,2)).numpy();print("  BN",i,"corr mean %.3f logvar %.3f"%(np.corrcoef(mu,l.running_mean)[0,1],np.corrcoef(np.log(v),np.log(l.running_var))[0,1]),"med ratio %.3f"%np.median(v/l.running_var.numpy()),"rms z %.3f"%np.sqrt((((mu-l.running_mean.numpy())**2)/l.running_var.numpy()).mean()))
            h=l(h)
for s in (1,3.25): print("input x",s);cor(load(),(x*s).astype('f'))
xn=(x/r[:,None]*.05).astype('f');print("clipnorm .05");cor(load(),xn)
