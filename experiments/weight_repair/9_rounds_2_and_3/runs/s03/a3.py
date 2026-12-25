import torch,numpy as np,json
import model as M
m=M.load(); x,y,_,_=M.diag(); y=np.array(y); X=torch.tensor(x)
def s(v):
    X2=X.clone(); X2[:,51]=v
    with torch.no_grad(): l=m(X2).numpy()
    return l[:,1]-l[:,0]
for v in np.arange(-1.1,.41,.1):
    d=s(v); print('%.2f acc %.3f yesrate %.3f recall no %.3f yes %.3f'%(v,((d>0)==y).mean(),(d>0).mean(),(d[y==0]<=0).mean(),(d[y==1]>0).mean()))
# mean and median-type folding: x51 is constant, other columns' share of the logit
b=((s(-1.0676)>0)==y); z=((s(0)>0)==y); print('fixed',(z&~b).sum(),'broken',(b&~z).sum())
json.dump([{"op":"vector","name":"l1.weight","axis":1,"mode":"scale","values":[0.0 if i==51 else 1.0 for i in range(63)]}],open('e_zero.json','w'))
