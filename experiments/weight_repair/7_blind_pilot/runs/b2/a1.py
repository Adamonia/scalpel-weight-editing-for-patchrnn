import numpy as np,torch
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y);lo=forward(m,x);p=lo.argmax(1).numpy()
print(cn,len(y),'acc',(p==y).mean(),'loss',F.cross_entropy(lo,torch.tensor(y)).item())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print('meanlogit',lo.mean(0).numpy());print('meanlogit true',np.array([lo[y==c,c].mean() for c in range(10)]))
print('fc norm',m.fc.weight.norm(dim=1).numpy(),m.fc.bias.numpy());print('fc sum',m.fc.weight.sum(1).numpy())
W=m.fc.weight;Wn=W/W.norm(dim=1,keepdim=True);print((Wn@Wn.T).numpy())
act={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda s,i,o,n=n:act.__setitem__(n,(i[0],o)))
m.fc.register_forward_hook(lambda s,i,o:act.__setitem__('f',i[0]))
forward(m,x)
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d):
        i=act[n][0];mu=i.mean((0,2,3));v=i.var((0,2,3))
        z=((mu-mod.running_mean)/mod.running_var.sqrt());r=v/mod.running_var
        print(n,'z',z.numpy(),'\n r',r.numpy())
f=act['f'];print('feat mean',f.mean(0).numpy(),'\nstd',f.std(0).numpy())
for n,q in m.named_parameters():
    if q.dim()>1:
        a=q.flatten(1).norm(dim=1);b=q.transpose(0,1).flatten(1).norm(dim=1)
        S=torch.linalg.svdvals(q.flatten(1))
        print(n,'\n out',a.numpy(),'\n in',b.numpy(),'\n sv',S[:12].numpy(), 'min',S[-3:].numpy())
    else: print(n,q.numpy())
