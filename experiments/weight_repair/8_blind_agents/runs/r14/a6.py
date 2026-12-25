import torch,numpy as np,copy
import model as M
m=M.load(); x,y,c,t=M.diag(); y=np.asarray(y); B=torch.nn.BatchNorm1d
def recal(m,x,which=(1,4,7,10),var=True):
  m=copy.deepcopy(m); h=torch.from_numpy(x).unsqueeze(1)*5
  with torch.no_grad():
    for i,l in enumerate(m.f):
      if i in which:
        l.running_mean.copy_(h.mean((0,2))); 
        if var: l.running_var.copy_(h.var((0,2)))
      h=l(h)
  return m
def acc(m,x=x,y=y):
  with torch.no_grad(): return round(float((M.forward(m,x).argmax(1).numpy()==y).mean()),3)
for w in [(1,),(1,4),(1,4,7),(1,4,7,10),(4,),(7,),(10,),(4,7,10)]: print('recal',w,acc(recal(m,x,w)),'mean only',acc(recal(m,x,w,False)))
rng=np.random.default_rng(0); a=[]
for _ in range(6):
  p=rng.permutation(300); a.append((acc(recal(m,x[p[:150]]),x[p[150:]],y[p[150:]]),acc(m,x[p[150:]],y[p[150:]])))
print('split-half recal vs orig',np.array(a).mean(0),a)
# conv1 low-pass / Wiener under autocov
W0=m.f[0].weight.detach().clone()
T=np.arange(40)[:,None]-np.arange(40)[None]
P=(np.abs(np.fft.rfft(x,16384,axis=1))**2).mean(0); R=np.fft.irfft(P)[:40]/5120; nv=.004**2
Rt=R[np.abs(T)]
for g in [0,.5,1,2,4]:
  H=np.eye(40)-g*nv*np.linalg.inv(Rt+g*nv*np.eye(40)) if g else np.eye(40)
  k=copy.deepcopy(m); k.f[0].weight.data=torch.from_numpy((W0[:,0].numpy()@H).astype('float32'))[:,None]; print('wiener',g,acc(k),'recal',acc(recal(k,x)))
for fc in [1000,1500,2000,3000]:
  D=np.fft.irfft((np.fft.rfft(np.eye(120)[40:80],axis=1)*(np.fft.rfftfreq(120)*8000<=fc)),axis=1,n=120)[:,40:80]
  k=copy.deepcopy(m); k.f[0].weight.data=torch.from_numpy((W0[:,0].numpy()@D).astype('float32'))[:,None]; print('lowpass',fc,acc(k),'recal',acc(recal(k,x)))
