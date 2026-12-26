import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=220)
m=load();x,y,c,_=diag();y=np.asarray(y);print(c,np.asarray(x).shape,np.asarray(x).mean())
st={}
def h(n):
    def f(mod,i,o): st[n]=(i[0].detach(),o.detach())
    return f
for n,l in m.named_modules(): 
    if n: l.register_forward_hook(h(n))
with torch.no_grad(): z=forward(m,x)
p=z.argmax(1).numpy();cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1)
print('acc',(p==y).mean());print(cm);print('mean logit',z.mean(0).numpy(),'\nstd',z.std(0).numpy())
print('CE',F.cross_entropy(z,torch.tensor(y)).item())
print('fc bias',m.fc.bias.detach().numpy());print('fc norm',m.fc.weight.norm(dim=1).detach().numpy(),'mean',m.fc.weight.mean(1).detach().numpy())
C=np.corrcoef(m.fc.weight.detach().numpy());print(C)
for n,l in m.named_modules():
    if isinstance(l,nn.BatchNorm2d):
        i=st[n][0];mu=i.mean((0,2,3));v=i.var((0,2,3))
        print(n,'dmean/sd',((mu-l.running_mean)/l.running_var.sqrt()).numpy(),'\n var ratio',(v/l.running_var).numpy())
    if isinstance(l,nn.Conv2d):
        w=l.weight.detach();print(n,'out norm',w.flatten(1).norm(dim=1).numpy(),'\n in norm',w.transpose(0,1).flatten(1).norm(dim=1).numpy())
        if w.shape[0]>1:
            a=F.normalize(w.flatten(1),dim=1);q=(a@a.T-torch.eye(len(a))).abs();print(' maxcos',q.max().item(),divmod(q.argmax().item(),len(a)), 'zeros',(w==0).sum().item(),'uniq',w.unique().numel(),w.numel())
        if min(w.flatten(1).shape)>1: print(' sv',torch.linalg.svdvals(w.flatten(1)).numpy())
print('fc sv',torch.linalg.svdvals(m.fc.weight.detach()).numpy())
f=st['fc'][0];print('feat mean',f.mean(0).numpy(),'\nfeat sd',f.std(0).numpy())
