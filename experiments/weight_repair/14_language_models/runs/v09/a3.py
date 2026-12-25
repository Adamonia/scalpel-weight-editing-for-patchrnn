import torch,numpy as np,model
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=model.load();X,y,names,_=model.diag();y=np.array(y)
inp={}
for n,mod in m.named_modules():
    if n: mod.register_forward_hook(lambda mod,i,o,n=n: inp.__setitem__(n,i[0].detach()))
with torch.no_grad(): L=model.forward(m,X).numpy()
sd=m.state_dict()
print(names)
def solve(ns,yy=y):
    A=[];B=[]
    for n in ns:
        x=inp[n];rm=sd[n+'.running_mean'].numpy();rv=sd[n+'.running_var'].numpy();s=np.sqrt(rv)
        M=np.stack([(x[yy==c].mean((0,2,3)).numpy()-rm)/s for c in range(10)],1)
        S=np.stack([((x[yy==c].numpy()-rm[:,None,None])**2).mean((0,2,3))/rv-1 for c in range(10)],1)
        A+=[M];B+=[np.zeros(len(rm))]
    A=np.concatenate(A);A2=np.vstack([A,100*np.ones(10)]);b=np.r_[np.concatenate(B),100]
    w,r=nnls(A2,b);u=np.ones(10)/10
    return w,np.linalg.norm(A@w)/len(A)**.5,np.linalg.norm(A@u)/len(A)**.5
bn=[f'body.{b}.{k}' for b in range(3) for k in('b1','b2')]
for n in bn: print(n,*solve([n]))
print('all',*solve(bn))
# predicted second moment ratio under prior
w=solve(bn)[0]
n='body.2.b2';x=inp[n];rm=sd[n+'.running_mean'].numpy();rv=sd[n+'.running_var'].numpy()
S=np.stack([((x[y==c].numpy()-rm[:,None,None])**2).mean((0,2,3))/rv for c in range(10)],1)
print('var ratio b2 uniform',S.mean(1).mean(),'under prior',(S@w).mean(),(S@w).std())
def met(L,t=''):
    p=L.argmax(1);r=[(p[y==c]==c).mean() for c in range(10)];print(t,'acc %.3f bal %.3f'%((p==y).mean(),np.mean(r)),np.array(r))
met(L,'base')
wc=np.clip(w,.003,None)
for t in(.5,1,1.5):met(L-t*np.log(wc/wc.mean()),f'logit adj {t}')
h=inp['fc'].numpy();rng=np.random.default_rng(0)
# leave-one-out nearest class mean on features = feature quality
s=h.std(0);ok=0
for i in range(300):
    k=np.arange(300)!=i;M=np.stack([h[k&(y==c)].mean(0) for c in range(10)]);ok+=(((M-h[i])/s)**2).sum(1).argmin()==y[i]
print('LOO NCM',ok/300)
pr=np.exp(L-L.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True)
print('confidence mean',pr.max(1).mean(),'mean softmax',pr.mean(0))
