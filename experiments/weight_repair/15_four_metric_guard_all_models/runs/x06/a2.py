import numpy as np,torch
from model import *
m=load();x,y,_,_=diag();x=np.asarray(x);y=np.asarray(y)
print('duration unique',np.unique(x[:,51]))
def S(x):
    with torch.no_grad(): l=forward(m,x.astype('float32')).numpy()
    return l[:,1]-l[:,0]
def rep(s,n):
    p=s>0;pos=s[y==1];neg=s[y==0]
    print(n,'acc%.3f rec1 %.3f rec0 %.3f AUC %.3f mean %.2f med %.2f'%((p==y).mean(),p[y==1].mean(),1-p[y==0].mean(),(pos[:,None]>neg).mean(),s.mean(),np.median(s)))
for d in [-1.07,-.75,-.5,-.25,0,.25,.5,.75,1,1.5,2,3]:
    z=x.copy();z[:,51]=d;rep(S(z),'dur %.2f'%d)
# sensitivity comparison: +1sd shift effect per numeric feature; category ablation
b=S(x)
for i in range(63):
    z=x.copy()
    z[:,i]=z[:,i]+1 if x[:,i].std()==0 or i in(0,51,52,53,54,58,59,60,61,62) else 0
    print(i,round(float((S(z)-b).mean()),2),round(float(abs(S(z)-b).mean()),2),end=' | ')
