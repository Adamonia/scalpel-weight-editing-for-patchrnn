import torch,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from a3 import *
from scipy.stats import kurtosis
print('bias kurt (uniform init=-1.2)',[round(float(kurtosis(l.bias.numpy())),2) for l in m.l],'w kurt',[round(float(kurtosis(l.weight.numpy().ravel())),2) for l in m.l])
print('dead-unit w kurt by layer (untrained-looking)')
W=m.l[8].weight;N=F.normalize(W,dim=1);print('head cos\n',(N@N.T).numpy().round(2))
for i in range(8):
    U,S,V=torch.linalg.svd(m.l[i].weight);U2,S2,V2=torch.linalg.svd(m.l[i+1].weight)
    print(i,'align top5 out->next in',torch.linalg.svdvals(U[:,:5].T@V2[:5].T).numpy())
U,S,V=torch.linalg.svd(m.l[0].weight);K=V[:6].reshape(6,32,33)
print('L0 topV autocorr mel',[(k[1:]*k[:-1]).sum().item()for k in K],'time',[(k[:,1:]*k[:,:-1]).sum().item()for k in K])
xc=x.flatten(1)-x.flatten(1).mean(0);print('L0 topV data sd',(xc@V[:12].T).std(0).numpy())
def marg(n):
    L=n(x);b=torch.zeros(10)
    for _ in range(300): b-=.3*L.std()/4*torch.log(10*(L+b).softmax(1).mean(0)+1e-9)
    n.l[8].bias.add_(b);return n
print('marginal match',ev(marg(load())));print('z+marg',ev(marg(repair(None,[],hd))))
for p in(.25,.5,.75,1,1.25):
    print('head sd^-p',p,ev(repair(None,[],lambda mu,sd:((sd.mean()/sd)**p,torch.zeros_like(mu)))))
for g in(.5,.7,.8,.9):
    fn=lambda mu,sd:(g,mu)
    for ls in(range(8),[0],[7],range(4),range(4,8)): print('g',g,list(ls),ev(repair(fn,ls)),'| +z',ev(repair(fn,ls,hd))[:26],'| +marg',ev(marg(repair(fn,ls)))[:26])
