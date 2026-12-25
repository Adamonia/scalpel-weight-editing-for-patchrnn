import torch,numpy as np,copy
from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
def ev(m,x=x,show=False):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    if show:
        C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    return round((p==y).mean(),4)
def ratios(m,x=x):
    h=torch.from_numpy(x).unsqueeze(1)*5
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if isinstance(l,nn.BatchNorm1d):
                r=(h.var((0,2))/l.running_var).numpy();z=((h.mean((0,2))-l.running_mean)/l.running_var.sqrt()).numpy();print("  BN",i,"ratio",np.percentile(r,[0,10,50,90,100]),"z",np.percentile(z,[0,10,50,90,100]))
            h=l(h)
print("input scale scan",[(s,ev(load(),(x*s).astype('f'))) for s in(1,1.5,2,2.5,3,3.25,3.5,4,5,6)])
print("per-clip rms pct",np.percentile(x.std(1),[0,10,50,90,100]))
for s in (.05,.0625,.08,.095,.1,.111,.125,.2):
    m=load();m.f[1].running_var*=s;print("var x",s,ev(m))
m=load();m.f[1].running_var*=.095;ratios(m);ev(m,show=True)
# per-layer BN recalibration
def recal(m,ids):
    h=torch.from_numpy(x).unsqueeze(1)*5
    with torch.no_grad():
        for i,l in enumerate(m.f):
            if i in ids: l.running_mean.copy_(h.mean((0,2)));l.running_var.copy_(h.var((0,2)))
            h=l(h)
    return m
for ids in([1],[1,4],[1,4,7],[1,4,7,10],[4],[7],[10],[4,7,10]): print("recal",ids,ev(recal(load(),ids)))
print("recal all");ev(recal(load(),[1,4,7,10]),show=True)
# conv1 spectra
W=load().f[0].weight[:,0].detach().numpy();S=np.abs(np.fft.rfft(W,80,axis=1));print("peak Hz",S.argmax(1)*100)
r=[];h=torch.from_numpy(x).unsqueeze(1)*5
with torch.no_grad(): m=load();r=(m.f[0](h).var((0,2))/m.f[1].running_var).numpy()
print("ratio by filter",r)
