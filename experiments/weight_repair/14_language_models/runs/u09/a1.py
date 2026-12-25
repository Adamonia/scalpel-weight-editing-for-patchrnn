import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=3,suppress=True,linewidth=190)
m=load();x,y,c,t=diag();y=np.asarray(y);l=forward(m,x);p=l.argmax(1).numpy()
print(c,np.asarray(x).shape,'acc',(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print('mean logits',l.mean(0).numpy(),'std',l.std(0).numpy())
print('fc b',m.fc.bias.numpy(),'norm',m.fc.weight.norm(dim=1).numpy(),'sum',m.fc.weight.sum(1).numpy())
print('fc col norm',m.fc.weight.norm(dim=0).numpy())
for n,w in m.state_dict().items():
    if 'num_b' in n: print(n,w.item());continue
    if w.dim()>1: f=w.flatten(1);print(n,tuple(w.shape),'std %.4f max %.3f uniq %d zero %d'%(w.std(),w.abs().max(),w.unique().numel(),(w==0).sum()),'\n out',f.norm(dim=1).numpy(),'\n in',w.transpose(0,1).flatten(1).norm(dim=1).numpy())
    elif 'fc' not in n: print(n,w.numpy())
h={}
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d): k.register_forward_hook(lambda k,i,o,n=n:h.__setitem__(n,i[0]))
forward(m,x)
for n,a in h.items():
    k=m.get_submodule(n);print(n,'z',((a.mean((0,2,3))-k.running_mean)/k.running_var.sqrt()).numpy(),'\n vr',(a.var((0,2,3))/k.running_var).numpy())
