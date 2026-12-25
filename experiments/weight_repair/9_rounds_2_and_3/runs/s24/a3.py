import torch
from model import *
torch.set_printoptions(precision=2,sci_mode=False,linewidth=220)
m=load(); x,y,names,_=diag(); y=torch.as_tensor(y)
H={}
for n,mod in m.named_modules():
    if isinstance(mod,(nn.BatchNorm2d,nn.Conv2d)): mod.register_forward_hook(lambda s,i,o,n=n:H.__setitem__(n,(i[0],o)))
with torch.no_grad(): lo=forward(m,x)
B=m.body[2]
for l in ['b1','b2']:
    a=H['body.2.'+l][0]; b=getattr(B,l); mu=a.mean((0,2,3)); 
    d=(mu-b.running_mean)
    w={'b1':B.c1,'b2':B.c2}[l].weight.data; s=w.sum((2,3)) # DC response
    inp=H['body.2.c1' if l=='b1' else 'body.2.c2'][0]
    print(l,'shift norm',d.norm(),'cos of shift with DC columns',F.cosine_similarity(s,d[:,None],dim=0))
    U,S,V=torch.linalg.svd(w.flatten(1)); print('top S',S[:6],'cos shift,U',(U.T@F.normalize(d,dim=0))[:6]); 
    U2,S2,V2=torch.linalg.svd(s); print('DC S',S2[:6],'cos',(U2.T@F.normalize(d,dim=0))[:6])
    vv=V[0].view(-1,3,3); print('V0 channel energy',vv.flatten(1).norm(dim=1)); print('V0 spatial',(vv**2).sum(0)); print('U0',U[:,0])
    z=(a.mean((2,3))-b.running_mean)/b.running_var.sqrt()
    top=(d/b.running_var.sqrt()).abs().argsort(descending=True)[:6]
    print('top ch',top,'\nper class mean z\n',torch.stack([z[y==c][:,top].mean(0) for c in range(10)]))
    # excess covariance direction
    A=a.transpose(0,1).flatten(1)/b.running_var.sqrt()[:,None]; C=torch.cov(A); e,Q=torch.linalg.eigh(C); print('eig',e[-5:],'top dir·shift',F.normalize(d/b.running_var.sqrt(),dim=0)@Q[:,-3:])
print('b1 ch32 spatial map mean',H['body.2.b1'][0][:,32].mean(0),B.b1.running_mean[32],B.b1.running_var[32])
print('spatial b2 dev', (H['body.2.b2'][1]).mean((0,1)))
print('c1 row32 kernel energies by input',B.c1.weight.data[32].flatten(1).norm(dim=1))
# kurtosis of weights per row
for n,p in m.named_parameters():
    if p.dim()==4 and p.shape[2]==3:
        q=p.data.flatten(1); k=((q-q.mean(1,True))**4).mean(1)/q.var(1)**2; print(n,'row kurt max',k.max(),k.argmax(),'med',k.median(),'top abs',p.data.abs().flatten().topk(8)[0])
