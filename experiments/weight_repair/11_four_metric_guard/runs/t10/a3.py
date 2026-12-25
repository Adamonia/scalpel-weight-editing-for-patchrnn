import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
x,y,c,_=diag();y=np.array(y);x=np.asarray(x)
rms=x.std(1);pk=np.abs(x).max(1);print('rms pct',np.percentile(rms,[0,5,25,50,75,95,100])*100,'peak',np.percentile(pk,[0,5,25,50,75,95,100]))
nz=(np.abs(x)>1e-9).mean(1);print('nonzero frac',np.percentile(nz,[0,25,50,100]))
m=load();sd=m.state_dict()
def mets(m,xx):
    with torch.no_grad(): p=forward(m,xx.astype(np.float32)).argmax(1).numpy()
    return p
p=mets(m,x);q=np.argsort(rms)
print('acc by rms quintile',[(p[i]==y[i]).mean().round(2) for i in np.array_split(q,5)])
for g in (1,1.5,2,2.5,3,3.5,4,5,7,10): print('gain',g,(mets(m,x*g)==y).mean().round(3))
print('peak-norm 1',(mets(m,x/pk[:,None])==y).mean(),'rms-norm .1',(mets(m,x/rms[:,None]*.1)==y).mean())
W=sd['f.0.weight'][:,0].numpy();f=np.abs(np.fft.rfft(W,256))**2;cf=(f*np.linspace(0,4000,129)).sum(1)/f.sum(1)
P=(np.abs(np.fft.rfft(x))**2).mean(0);P=P[:2560].reshape(32,-1).mean(1);print('spectrum dB /125Hz',10*np.log10(P/P.max()))
a=torch.nn.functional.conv1d(torch.tensor(x*5).unsqueeze(1).float(),sd['f.0.weight'],sd['f.0.bias'],8,20) 
v=a.var((0,2)).numpy();rv=sd['f.1.running_var'].numpy();o=np.argsort(cf)
print('centroid',cf[o]);print('ratio',(v/rv)[o]);print('running_var*100',rv[o]*100);print('running_mean-bias max',(sd['f.1.running_mean']-sd['f.0.bias']).abs().max())
# batchnorm restats sequentially, per layer drift after gain
for name,g in (('gain3.3',3.3),):
    for i in (1,4,7,10):
        def h(s,A,O,i=i):
            t=A[0];r=t.var((0,2))/s.running_var;z=(t.mean((0,2))-s.running_mean)/s.running_var.sqrt();print('BN',i,'var ratio %.2f (%.2f-%.2f) z rms %.3f max %.2f'%(r.mean(),r.min(),r.max(),z.pow(2).mean().sqrt(),z.abs().max()))
        m.f[i].register_forward_hook(h)
    p=mets(m,x*g)
cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1);print(cm)
