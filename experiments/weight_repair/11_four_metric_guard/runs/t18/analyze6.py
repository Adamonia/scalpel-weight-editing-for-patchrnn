import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
from sklearn.metrics import roc_auc_score
m=model.load();x,y,cn,t=model.diag();y=np.asarray(y);X=np.asarray(x,dtype=np.float32)
def auc(A):
    with torch.no_grad(): lo=m(torch.from_numpy(A)).numpy()
    return roc_auc_score(y,lo[:,1]-lo[:,0])
base=auc(X);print('base auc',round(base,4))
names=open('columns.txt').read().split('\n')
drops=[]
for j in range(63):
    A=X.copy();A[:,j]=0.0;drops.append(base-auc(A))
o=np.argsort(drops)[::-1]
print('largest AUC drops when feature zeroed:',[(names[j].split(' ',1)[1],round(drops[j],3)) for j in o[:8]])
print('features whose zeroing raises AUC:',[(names[j].split(' ',1)[1],round(drops[j],3)) for j in o[-4:]])
