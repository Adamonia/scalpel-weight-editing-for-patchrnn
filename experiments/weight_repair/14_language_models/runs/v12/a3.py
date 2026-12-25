from model import *
import json
from sklearn.metrics import roc_auc_score,matthews_corrcoef as mcc,balanced_accuracy_score as ba
m=load();x,y,c,t=diag();y=np.array(y);v=float(x[0,51]);print("duration const",np.unique(x[:,51]))
W=m.l1.weight.detach().numpy()
rng=np.random.default_rng(0)
def S(X): return np.diff(forward(m,X).detach().numpy())[:,0]
rows={}
for d in [v,-.75,-.5,-.25,0,.25,.5,.75,1,1.5,2,3,4]:
    X=x.copy();X[:,51]=d;s=S(X);rows[d]=s;q=s>0
    print("dur %.2f pos %.3f acc %.3f ba %.3f mcc %.3f auc %.3f bestacc %.3f median %.2f"%(d,q.mean(),(q==y).mean(),ba(y,q),mcc(y,q),roc_auc_score(y,s),max(((s>b)==y).mean() for b in np.arange(-9,6,.1)),np.median(s)))
# sensitivity per s.d. against other numeric columns
b=x.copy();b[:,51]=0
for i in [51,52,53,54,58,59,60,61,62]:
    A=b.copy();B=b.copy();A[:,i]-=1;B[:,i]+=1;print(i,"dmargin per sd %.2f"%((S(B)-S(A)).mean()/2))
