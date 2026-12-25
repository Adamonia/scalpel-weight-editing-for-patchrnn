import torch,numpy as np,model
from sklearn.metrics import *
m=model.load();x,y,c,_=model.diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
def met(p): return [round(float(f),3) for f in (accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p))]
def D(x):
    with torch.no_grad(): L=model.forward(m,x).numpy()
    return L[:,1]-L[:,0]
w=m.l1.weight.detach()[:,51];print('dur value',np.unique(x[:,51]),'out.bias',m.out.bias.detach().numpy())
for v in (-1.09,-.75,-.5,-.25,0,.25,.5,1,2,3):
    x2=x.copy();x2[:,51]=v;d=D(x2)
    print('dur',v,'meandiff %.2f median %.2f'%(d.mean(),np.median(d)),'AUC %.3f'%roc_auc_score(y,d),met(d>0),'| centred at median',met(d>np.median(d)),'| b=1,2:',met(d>-1),met(d>-2))
# sensitivity in std units: mean |change of logit| for +1 sd of each varying column
s=[]
for i in range(63):
    a=x.copy();a[:,51]=0;b=a.copy();b[:,i]+=1;s.append(np.abs(D(b)-D(a)).mean())
o=np.argsort(s)[::-1][:8];print('sens top',[(int(i),round(float(s[i]),2)) for i in o])
