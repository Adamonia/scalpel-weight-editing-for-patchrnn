import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y);lo=forward(m,x);p=lo.argmax(1).numpy()
print(c,(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print(lo.mean(0).numpy())
for n,t in m.state_dict().items():
    if t.dim()==0: print(n,t);continue
    print(n,tuple(t.shape),'mean %.3f std %.3f max %.3f'%(t.mean(),t.std(),t.abs().max()))
    f=t.reshape(len(t),-1);print('  ',(f.norm(dim=1) if t.dim()>1 else t).numpy())
    if t.dim()>1: print('  in',t.transpose(0,1).reshape(t.shape[1],-1).norm(dim=1).numpy())
acts={}
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d):
        k.register_forward_hook(lambda k,i,o,n=n:acts.__setitem__(n,(i[0],k)))
forward(m,x)
for n,(i,k) in acts.items():
    print(n,'dmean/sd',((i.mean((0,2,3))-k.running_mean)/k.running_var.sqrt()).numpy());print('  var ratio',(i.var((0,2,3))/k.running_var).numpy())
