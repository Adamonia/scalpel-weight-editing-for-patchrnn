import torch,numpy as np,json,collections,warnings;warnings.filterwarnings("ignore")
from model import *
from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
h=torch.load("feat.pt");X,y,cn,t=diag();y=np.array(y);cnt=collections.Counter(y)
m4=lambda O:[round(float(v),4) for v in(lambda p:((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p)))(O.argmax(1).numpy())]
W0=W-W.mean(0);_,_,V=torch.linalg.svd(W0,full_matrices=False);s=W0@V[0];sg=torch.sign(s[137]);u=V[0]*sg;s=s*sg;z=s/s.std();b2=b+1.2*z
O=h@W.T+b2;p=O.argmax(1).numpy()
for sc in(0,.03,.06,.09): print("scale",sc,{a:m4(h@(W*(1+sc*z)[:,None]).T+b+a*z) for a in(.6,.8,1.,1.2)})
# partial removal of PC1 with bias compensation
for r in(0,.25,.5,.75,1): print("remove frac",r,{a:m4(h@(W-r*torch.outer(s,u)).T+b+a*z) for a in(.8,1.,1.2,1.4)})
# row norm normalisation of the non-PC1 part
Wc=W-torch.outer(s,u);n=Wc.norm(dim=1);print("corr resid norm,s",np.corrcoef(n,s)[0,1])
for tau in(.5,1): print("tau",tau,{a:m4(h@(W*((n.mean()/n)**tau)[:,None]).T+b+a*z) for a in(.8,1.,1.2,1.4)})
print("still wrong classes",collections.Counter((cn[y[i]],cn[p[i]],round(z[y[i]].item(),1),round(z[p[i]].item(),1)) for i in range(300) if p[i]!=y[i]).most_common(40))
