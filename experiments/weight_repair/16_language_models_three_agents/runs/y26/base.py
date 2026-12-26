import sys,collections,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
m=M.load(); X,y,names,texts=M.diag()
print("n",len(X),"classes",len(names),"x0",X[0][:12] if len(X[0]) else X[0], "len range",min(map(len,X)),max(map(len,X)))
y=np.array(y); L=M.forward(m,X); p=L.argmax(1).numpy()
print("acc",(p==y).mean())
from sklearn.metrics import balanced_accuracy_score,f1_score,matthews_corrcoef
print("bal",balanced_accuracy_score(y,p),"f1",f1_score(y,p,average="macro"),"mcc",matthews_corrcoef(y,p))
c=collections.Counter(p.tolist()); print("pred hist top",c.most_common(10))
print("true classes", len(set(y.tolist())))
for i in range(8): print(repr(texts[i]) if texts else None, names[y[i]], names[p[i]])
np.save("/home/claude/runs14/y26/scripts/base_logits.npy",L.numpy())
