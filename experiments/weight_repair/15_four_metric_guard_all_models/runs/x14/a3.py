import torch,numpy as np,copy
from sklearn.metrics import balanced_accuracy_score as B,f1_score,matthews_corrcoef as M
from model import *
import a2
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m0=load();x,y,c,_=diag();y=np.asarray(y)
pr=a2.prior(['body.1.b2','body.2.b1','body.2.b2'])[0];pr=np.maximum(pr,.01);pr/=pr.sum();print('prior',pr)
def met(z): p=z.argmax(1);return np.round([(p==y).mean(),B(y,p),f1_score(y,p,average='macro'),M(y,p)],3)
def recal(names):
    m=copy.deepcopy(m0)
    for n in names:
        l=m.get_submodule(n);s={};h=l.register_forward_hook(lambda mod,i,o:s.__setitem__(0,i[0]))
        with torch.no_grad(): forward(m,x)
        h.remove();l.running_mean.copy_(s[0].mean((0,2,3)));l.running_var.copy_(s[0].var((0,2,3)))
    return m
lp=np.log(pr);lp-=lp.mean()
for nm,ns in (('orig',[]),('b2.2',['body.2.b2']),('block2',['body.2.b1','body.2.b2']),('all',[n for n,l in m0.named_modules() if isinstance(l,nn.BatchNorm2d)])):
    m=recal(ns)
    with torch.no_grad(): z=forward(m,x).numpy()
    W=m.fc.weight.detach().norm(dim=1).numpy()
    for t in (0,.5,1,1.5,2):
        p=(z-t*lp).argmax(1);print(nm,'tau',t,met(z-t*lp),'recall',np.array([(p[y==k]==k).mean() for k in range(10)]))
