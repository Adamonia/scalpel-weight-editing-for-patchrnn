import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(linewidth=170,suppress=True,precision=2)
m=load();x,y,c,_=diag();x=torch.from_numpy(np.asarray(x));y=np.asarray(y)
lo=forward(m,x);L=lo.numpy()
print('class mean logits');print(np.stack([L[y==k].mean(0) for k in range(10)]))
print('CE',F.cross_entropy(lo,torch.tensor(y)).item(),'conf',lo.softmax(1).max(1)[0].mean().item(),'top2',np.mean([(y[i] in np.argsort(-L[i])[:2]) for i in range(300)]))
print('own-class AUC',[round(float((L[y==k,k][:,None]>L[y!=k,k][None]).mean()),3) for k in range(10)])
f=lambda M:float((np.asarray(M).argmax(1)==y).mean())
print('col-centered acc',f(L-L.mean(0)),'z',f((L-L.mean(0))/L.std(0)))
# layer isolation: scale of bias/weights
import copy
for i in range(9):
    r=[]
    for g in(0,.5,.75,1.33,2,3):
        n=load();n.l[i].bias.mul_(g);r.append(f(n(x)))
    s=[]
    for g in(.5,.75,1.33,2,3):
        n=load();n.l[i].weight.mul_(g);s.append(f(n(x)))
    n=load();n.l[i].weight.sub_(n.l[i].weight.mean(0)) if i<8 else 0
    print(i,'bias*',np.array(r),'W*',np.array(s),'colmean removed',f(n(x)))
# input structure of L0 and data
W=m.l[0].weight;print('L0 col norm by mel row',W.norm(dim=0).view(32,33).norm(dim=1).numpy());print('by time',W.norm(dim=0).view(32,33).norm(dim=0).numpy())
print('x mean by mel',x.mean((0,2)).numpy());print('x mean by time',x.mean((0,1)).numpy());print('x sd by time',x.std((0,1)).numpy())
# identity / unit pairing, near dup
for i in range(8):
    W=m.l[i].weight;b=m.l[i].bias;N=F.normalize(W,dim=1);G=N@N.T;G.fill_diagonal_(0)
    U,S,V=torch.linalg.svd(W);print(i,'maxcos',G.max().item(),'min',G.min().item(),'diag mean',W.diagonal().mean().item(),'corr rn/b',np.corrcoef(W.norm(dim=1),b)[0,1],'min svs',S[-6:].numpy(),'blockstd',W[:256].std().item(),W[256:].std().item())
