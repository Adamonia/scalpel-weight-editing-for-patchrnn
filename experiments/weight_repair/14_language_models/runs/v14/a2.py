import torch,numpy as np,copy
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m0=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);Y=torch.tensor(y)
def rep(m,g=1.,recal=(),x=x):
    m=copy.deepcopy(m);h=torch.from_numpy(x).float().unsqueeze(1)*5*g;s=[]
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d):
            mu=h.mean((0,2));va=h.var((0,2));z=((mu-l.running_mean)/l.running_var.sqrt());q=va/l.running_var
            s.append("%d: |z| %.2f ratio %.2f[%.2f-%.2f]"%(i,z.abs().mean(),q.median(),q.min(),q.max()))
            if i in recal: l.running_mean.copy_(mu);l.running_var.copy_(va)
        h=l(h)
    o=m.fc(h.mean(2)+h.max(2)[0]);p=o.argmax(1)
    print("g",g,"recal",recal,"acc %.3f loss %.3f"%((p==Y).float().mean(),F.cross_entropy(o,Y)),"pred",np.bincount(p.numpy(),minlength=10),"\n   "," | ".join(s));return m
for g in (1,1.5,2,2.5,3,3.3,3.6,4,5): rep(m0,g)
print()
for r in ((1,),(4,),(7,),(10,),(1,4),(1,4,7),(4,7,10),(1,4,7,10)): rep(m0,1.,r)
print("input rms per sample",np.percentile(x.std(1),[0,10,50,90,100]))
e=np.abs(x);print("silence frac",(e<1e-4).mean(),"zeros",(x==0).mean(),"dc",x.mean())
S=(np.abs(np.fft.rfft(x))**2).mean(0);print("spectrum 16 bands",S.reshape(-1)[:2560].reshape(16,-1).mean(1))
print("noise floor", np.percentile(x.reshape(300,-1,64).std(2),[1,5,10,25,50,75,95,99]))
