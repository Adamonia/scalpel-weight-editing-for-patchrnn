import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=190)
m=load();x,y,c,t=diag();y=np.asarray(y);h={}
m.fc.register_forward_hook(lambda k,i,o:h.__setitem__('f',i[0]))
for n in ['body.1.b1','body.1.b2','body.2.b1','body.2.b2']: m.get_submodule(n).register_forward_hook(lambda k,i,o,n=n:h.__setitem__(n,i[0]))
l=forward(m,x);W=m.fc.weight
print('fc col sum',W.sum(0).numpy());print('feat mean',h['f'].mean(0).numpy())
Y=np.eye(10)[y];print('sigmoid mean',torch.sigmoid(l).mean(0).numpy(),'softmax mean',l.softmax(1).mean(0).numpy(),'prior',Y.mean(0))
print('CE',F.cross_entropy(l,torch.tensor(y)).item(),'conf',l.softmax(1).max(1)[0].mean().item())
print('class-mean logits');print(np.stack([l[y==k].mean(0).numpy() for k in range(10)]))
# which class prior mix explains BN running stats: mean and second moment, simplex projected LS
def simplex(A,b,it=20000):
    p=np.ones(10)/10;L=np.linalg.norm(A,2)**2
    for _ in range(it):
        v=p-A.T@(A@p-b)/L;u=np.sort(v)[::-1];s=np.cumsum(u)-1;r=np.nonzero(u-s/np.arange(1,11)>0)[0][-1];p=np.maximum(v-s[r]/(r+1),0)
    return p
for n in ['body.1.b1','body.1.b2','body.2.b1','body.2.b2']:
    k=m.get_submodule(n);a=h[n];mu=k.running_mean;v=k.running_var;s=v.sqrt()
    z=(a-mu[None,:,None,None])/s[None,:,None,None]
    M=np.stack([z[y==j].mean((0,2,3)).numpy() for j in range(10)],1);Q=np.stack([(z[y==j]**2).mean((0,2,3)).numpy() for j in range(10)],1)
    A=np.vstack([M,Q]);b=np.r_[np.zeros(M.shape[0]),np.ones(M.shape[0])]
    p=simplex(A,b);u=np.ones(10)/10;print(n,'prior',p,'resid uniform %.3f fit %.3f'%(np.sqrt(((A@u-b)**2).mean()),np.sqrt(((A@p-b)**2).mean())))
# init structure of rows, cosines
Wc=W-W.mean(0);print('fc cos');print((F.normalize(Wc)@F.normalize(Wc).T).numpy())
f=h['f'];print('feat norm/class',[round(f[y==j].norm(dim=1).mean().item(),2) for j in range(10)])
# spectra of weight tensors
for n,w in m.state_dict().items():
    if w.dim()>1:
        s=torch.linalg.svdvals(w.flatten(1));print(n,s[:6].numpy(),'..',s[-3:].numpy(),'kurt %.2f'%(((w-w.mean())**4).mean()/w.var()**2))
# NCM ceiling of features (leave one out)
g=F.normalize(f-f.mean(0));cor=0
for i in range(300):
    k=np.arange(300)!=i;C=torch.stack([g[(y==j)&k].mean(0) for j in range(10)]);cor+=int((F.normalize(C)@g[i]).argmax()==y[i])
print('LOO nearest class mean',cor/300)
