import torch,numpy as np,json;torch.set_num_threads(1);np.set_printoptions(precision=3,suppress=True,linewidth=180)
import model
from scipy.optimize import nnls
m=model.load();X,y,names,_=model.diag();y=np.asarray(y);io={}
bn=[(n,k) for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
for n,k in bn: k.register_forward_hook(lambda s,i,o,n=n:io.__setitem__(n,i[0]))
with torch.no_grad(): L=model.forward(m,X).numpy()
def prior(idx):
    Ms,ts=[],[]
    for n,k in bn:
        x=io[n][idx];yy=y[idx];rm=k.running_mean.numpy();rv=k.running_var.numpy();sd=np.sqrt(rv);s=1/np.sqrt(len(rm))
        Ms.append(s*np.stack([x[yy==c].mean((0,2,3)).numpy()/sd for c in range(10)],1));ts.append(s*rm/sd)
        Ms.append(s*np.stack([(x[yy==c]**2).mean((0,2,3)).numpy()/rv for c in range(10)],1));ts.append(s*(rv+rm**2)/rv)
    M=np.r_[np.concatenate(Ms),10*np.ones((1,10))];t=np.r_[np.concatenate(ts),10]
    return nnls(M,t)[0]
pi=prior(np.arange(300));print('joint prior',pi)
rng=np.random.default_rng(0)
B=np.array([prior(rng.integers(0,300,300)) for _ in range(100)]);pb=B.mean(0);print('bootstrap mean',pb,'\nsd',B.std(0))
P=np.exp(L-L.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print('mean softmax on diag',P.mean(0))
T=np.stack([P[y==c].mean(0) for c in range(10)]);q=np.ones(10)/10
for _ in range(500): q=q@T
print('fixed-point prior',q)
def rep(tag,a):
    p=(L+a).argmax(1);print(tag,'acc %.3f'%(p==y).mean(),np.array([(p[y==c]==c).mean() for c in range(10)]))
rep('orig',0)
for fl in (.005,.01,.02):
    for nm,r in (('joint',pi),('boot',pb),('fixed',q)):
        r=np.maximum(r,fl);r=r/r.sum()
        for tau in (.5,1,1.5): rep(f'{nm} floor{fl} tau{tau}',-tau*np.log(r))
# off-class logit centring: remove mean logit each class unit gives on other classes
off=np.array([L[y!=c,c].mean() for c in range(10)]);print('off-class logit',off)
on=np.array([L[y==c,c].mean() for c in range(10)]);print('on-class logit',on)
