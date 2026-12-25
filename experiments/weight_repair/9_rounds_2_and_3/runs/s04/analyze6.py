import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, diag
from sklearn.metrics import roc_auc_score
m = load(); x,y,names,text = diag(); X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
def ev(mod,tag):
    with torch.no_grad(): o=mod(X).numpy()
    d=o[:,1]-o[:,0]; p=(d>0).astype(int)
    print(tag,"acc %.3f auc %.3f  yesrec %.3f norec %.3f predyes %.3f" % ((p==y).mean(),roc_auc_score(y,d),p[y==1].mean(),1-p[y==0].mean(),p.mean()))
ev(m,"base")
import copy
m2=copy.deepcopy(m)
with torch.no_grad(): m2.l1.weight[:,51]=0
ev(m2,"duration zeroed")
print("duration contribution to pre1 (per unit) mean %.3f max abs %.3f" % ((m.l1.weight[:,51]*(-1.068)).mean().item(), (m.l1.weight[:,51]*(-1.068)).abs().max().item()))
# compare typical per-feature constant contributions
print("sum of |W1[:,j]*mean x_j| typical", np.round(np.sort(np.abs(m.l1.weight.data.numpy()*np.asarray(x).mean(0)).sum(0))[-5:],2))
