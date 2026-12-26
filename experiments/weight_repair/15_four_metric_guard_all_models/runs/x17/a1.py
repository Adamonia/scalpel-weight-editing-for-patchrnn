import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x);y=np.asarray(y)
cols=open('columns.txt').read().replace(',','\n').split('\n');cols=[k.strip() for k in cols if k.strip()]
l=forward(m,x).detach().numpy();p=l.argmax(1);d=l[:,1]-l[:,0]
print(c,x.shape,len(cols),np.bincount(y),[[((y==i)&(p==j)).sum() for j in (0,1)] for i in (0,1)])
from sklearn.metrics import roc_auc_score as A
print('auc',A(y,d),'margin by class',[np.percentile(d[y==i],[5,25,50,75,95]) for i in(0,1)])
print('acc vs shift',[(s,((d+s>0)==y).mean().round(3),(((d+s>0)==1)[y==1].mean()+((d+s>0)==0)[y==0].mean())/2) for s in(-2,-1,-.5,0,.5,1,2)])
W=m.l1.weight.detach().numpy()
X=torch.tensor(x,dtype=torch.float32,requires_grad=True);o=m(X);g=torch.autograd.grad((o[:,1]-o[:,0]).sum(),X)[0].numpy()
for i in range(63):
  xx=x.copy();xx[:,i]=0;dd=forward(m,xx).detach().numpy();dd=dd[:,1]-dd[:,0]
  cy=np.corrcoef(x[:,i],y)[0,1] if x[:,i].std()>0 else 0
  print(i,cols[i] if i<len(cols) else '?','norm %.2f sal %.3f mean %.2f sd %.2f min %.1f max %.1f corr_y %.2f corr_d %.2f | zeroed acc %.3f auc %.3f flips %d'%(np.linalg.norm(W[:,i]),g[:,i].mean(),x[:,i].mean(),x[:,i].std(),x[:,i].min(),x[:,i].max(),cy,np.corrcoef(x[:,i],d)[0,1] if x[:,i].std()>0 else 0,((dd>0)==y).mean(),A(y,dd),((dd>0)!=p).sum()))
h=torch.tensor(x,dtype=torch.float32)
for n in('l1','l2','l3'):
  L=getattr(m,n);z=L(h).detach();h=F.relu(z);print(n,'dead',(h.max(0)[0]==0).sum().item(),'rownorm',np.sort(L.weight.norm(dim=1).detach().numpy())[[0,1,2,-3,-2,-1]],'colnorm',np.sort(L.weight.norm(dim=0).detach().numpy())[[0,1,2,-3,-2,-1]],'sv',torch.linalg.svdvals(L.weight.detach()).numpy()[:8],'topact',np.sort(h.mean(0).numpy())[-5:],'bias',L.bias.detach().numpy()[np.argsort(-abs(L.bias.detach().numpy()))[:5]])
print('out bias',m.out.bias)
