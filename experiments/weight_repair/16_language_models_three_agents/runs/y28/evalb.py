import sys;sys.path.insert(0,"/home/claude/runs14/y28")
import torch,numpy as np,model as M
from sklearn.metrics import f1_score,matthews_corrcoef,balanced_accuracy_score
m=M.load();X,y,names,texts=M.diag()
y=np.array(y);L=M.forward(m,X).numpy();p=L.argmax(1)
print("acc",(p==y).mean(),"bal",balanced_accuracy_score(y,p),"f1",f1_score(y,p,average="macro"),"mcc",matthews_corrcoef(y,p))
print("nclasses in diag",len(set(y.tolist())),"len",len(X),"logit absmax",np.abs(L).max(),"nan",np.isnan(L).sum())
from collections import Counter
print("pred counts top",Counter(p.tolist()).most_common(8))
acc={}
for c in sorted(set(y.tolist())):
    mk=y==c;acc[c]=(p[mk]==c).mean()
bad=sorted(acc.items(),key=lambda t:t[1])[:12]
print("worst classes",[(names[c],round(a,2),int((y==c).sum())) for c,a in bad])
np.save("/home/claude/runs14/y28/base_logits.npy",L)
