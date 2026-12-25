from model import *
from sklearn.metrics import *
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def mg(z):
    with torch.no_grad(): o=forward(m,z); return (o[:,1]-o[:,0]).numpy()
def met(s):
    p=(s>0).astype(int);return np.round([accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p)],3).tolist()
base=mg(x);print('base',met(base),'auc',roc_auc_score(y,base))
for i in range(63):
    if x[:,i].std()<1e-6: print(i,names[i],'const');continue
    a=x.copy();a[:,i]+=1; d=(mg(a)-base).mean()
    a=x.copy();a[:,i]=x[:,i].mean();s=mg(a)
    print(i,names[i],'corr_y %.2f slope %.2f corr_m %.2f'%(np.corrcoef(x[:,i],y)[0,1],d,np.corrcoef(x[:,i],base)[0,1]),met(s),'auc %.3f'%roc_auc_score(y,s))
