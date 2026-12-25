import torch,numpy as np,json
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=190)
m=load();x,y,c,t=diag();y=np.asarray(y);h={}
BN=[n for n,k in m.named_modules() if isinstance(k,nn.BatchNorm2d)]
for n in BN: m.get_submodule(n).register_forward_hook(lambda k,i,o,n=n:h.__setitem__(n,i[0]))
l=forward(m,x).numpy()
A=[];b=[]
for n in BN:
    k=m.get_submodule(n);z=(h[n]-k.running_mean[None,:,None,None])/k.running_var.sqrt()[None,:,None,None]
    A+=[np.stack([z[y==j].mean((0,2,3)).numpy() for j in range(10)],1),np.stack([(z[y==j]**2).mean((0,2,3)).numpy() for j in range(10)],1)];C=z.shape[1];b+=[np.zeros(C),np.ones(C)]
A=np.vstack(A);b=np.concatenate(b);L=np.linalg.norm(A,2)**2;p=np.ones(10)/10
for _ in range(30000):   # projected LS on simplex: class mix that reproduces stored BN stats
    v=p-A.T@(A@p-b)/L;u=np.sort(v)[::-1];s=np.cumsum(u)-1;r=np.nonzero(u-s/np.arange(1,11)>0)[0][-1];p=np.maximum(v-s[r]/(r+1),0)
print('BN-implied training prior',dict(zip(c,p.round(3))))
def met(l):
    q=l.argmax(1);C=np.zeros((10,10));np.add.at(C,(y,q),1);R=np.diag(C)/C.sum(1);f=2*np.diag(C)/(C.sum(0)+C.sum(1));return np.r_[(q==y).mean(),R.mean(),f.mean(),R]
print('base',met(l));q=np.maximum(p,.01);q/=q.sum()
for t in (.5,.75,1,1.25,1.5,2): print('LA tau',t,met(l-t*np.log(q)))
W=m.fc.weight.numpy();nr=np.linalg.norm(W,axis=1)
b0=m.fc.bias.numpy()
for t in (.5,1): print('tau-norm',t,met((l-b0)/nr**t+b0))
# BN stats set to balanced class mix, alone and with logit adjustment
B=['body.2.b2']
for S in (B,BN):
    m2=load()
    for n in S:
        k=m2.get_submodule(n);cap={};H=k.register_forward_hook(lambda k,i,o:cap.__setitem__('a',i[0]));forward(m2,x);H.remove();a=cap['a']
        w=torch.tensor((1/np.bincount(y,minlength=10))[y]/10).float();mu=(a.mean((2,3))*w[:,None]).sum(0);v=((a**2).mean((2,3))*w[:,None]).sum(0)-mu**2
        k.running_mean.copy_(mu);k.running_var.copy_(v)
    l2=forward(m2,x).numpy();print('BN bal',len(S),met(l2))
    for t in (.5,1,1.5): print('  + LA',t,met(l2-t*np.log(q)))
d=-np.log(q);d-=d.mean();print('bias add',d)
for t in (1,1.5): json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(v),4) for v in t*d]}],open('la%g.json'%t,'w'))
