import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=170)
x,y,cn,_=diag();x=np.asarray(x);y=np.asarray(y)
xr=np.sqrt((x**2).mean(1));print('rms pct',np.percentile(xr,[0,10,50,90,100]),'peak',np.percentile(abs(x).max(1),[0,10,50,90,100]))
def rep(m,t):
    h=torch.from_numpy(x).unsqueeze(1)*5;print('==',t)
    for i,l in enumerate(m.f):
        if isinstance(l,nn.BatchNorm1d):
            mu=h.mean((0,2));v=h.var((0,2));z=((mu-l.running_mean)/l.running_var.sqrt()).numpy();r=(v/l.running_var).numpy()
            print('BN',i,'|z| med %.2f max %.2f ch %d'%(np.median(abs(z)),abs(z).max(),abs(z).argmax()),'vr',np.percentile(r,[0,10,50,90,100]))
        h=l(h)
    o=forward(m,x).numpy();p=o.argmax(1);print('acc',(p==y).mean(),'pred',np.bincount(p,minlength=10),'recall',[round((p[y==k]==k).mean(),2) for k in range(10)])
m=load();r1=m.f[1].running_var.clone()
c=m.f[0](torch.from_numpy(x).unsqueeze(1)*5).var((0,2));print('ratio ch',(c/r1).numpy(),'corr log',np.corrcoef(c.log(),r1.log())[0,1])
for s in (.05,.07,.09,.125,.2,.25): m=load();m.f[1].running_var*=s;rep(m,'rv1 x%g'%s)
m=load();m.f[1].running_var.copy_(c);rep(m,'rv1=measured')
m=load()
for j in (1,4,7,10):
    b=m.f[j];h=m.f[:j](torch.from_numpy(x).unsqueeze(1)*5);b.running_mean.copy_(h.mean((0,2)));b.running_var.copy_(h.var((0,2)))
rep(m,'all BN recal')
