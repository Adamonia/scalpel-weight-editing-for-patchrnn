import torch,numpy as np,json
from model import *
from sklearn.metrics import roc_auc_score as A,f1_score as f1,matthews_corrcoef as M,balanced_accuracy_score as B
m=load();x,y,_,_=diag();x=np.asarray(x);y=np.asarray(y);D=[]
def r(t,d):p=(d>0).astype(int);print(t,'acc %.3f bal %.3f f1 %.3f mcc %.3f auc %.3f posrate %.3f'%((p==y).mean(),B(y,p),f1(y,p,average='macro'),M(y,p),A(y,d),p.mean()))
def f(c):
  z=x.copy();z[:,51]=c;l=forward(m,z).detach().numpy();return l[:,1]-l[:,0]
for c in(-1.07,-.75,-.5,-.35,-.25,0,.25,.5,.75,1,1.5):r(c,f(c))
# marginalise over a log-normal-like duration (mean 0, sd 1, floor -1.07)
rng=np.random.default_rng(0);s=np.log(1+1/1.07**2)**.5
cs=np.exp(rng.normal(np.log(1.07)-s*s/2,s,200))-1.07
P=np.mean([1/(1+np.exp(-f(c))) for c in cs],0);r('marginal',P-.5)
print('mean logit slope',np.mean(f(0)-f(-1.07)),'duration col',x[:3,51])
w=m.l1.weight[:,51].detach().numpy()
json.dump([{"op":"vector","name":"l1.weight","axis":1,"mode":"scale","values":[0. if i==51 else 1. for i in range(63)]}],open('e1.json','w'))
