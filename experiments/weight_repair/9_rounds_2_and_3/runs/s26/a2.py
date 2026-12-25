import torch,numpy as np
import model as M
m=M.load();x,y,names,_=M.diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
X=torch.tensor(x,requires_grad=False)
W=m.l1.weight.data
def lg(x):
    with torch.no_grad(): p=M.forward(m,x);return (p[:,1]-p[:,0]).numpy()
b=lg(x);acc=lambda l:((l>0)==y).mean()
print('base',acc(b),'corr of logit',np.corrcoef(b,y)[0,1])
# finite-difference effect
for i,c in enumerate(cols):
    x0=x.copy();x0[:,i]=0;l0=lg(x0)
    xp=x.copy();xp[:,i]+=.5;xm=x.copy();xm[:,i]-=.5
    s=lg(xp)-lg(xm)
    print('%2d %-28s norm %.2f mean %6.2f std %5.2f min %6.2f max %6.2f r(y) %5.2f r(res) %5.2f | slope %6.2f sd %.2f | abl acc %.3f dlog %.2f'%(i,c,W[:,i].norm(),x[:,i].mean(),x[:,i].std(),x[:,i].min(),x[:,i].max(),np.nan_to_num(np.corrcoef(x[:,i],y)[0,1]) if x[:,i].std()>0 else 0,np.corrcoef(x[:,i],y-1/(1+np.exp(-b)))[0,1] if x[:,i].std()>0 else 0,s.mean(),s.std(),acc(l0),np.abs(l0-b).mean()))
# dead units
h=X
with torch.no_grad():
    for n in ['l1','l2','l3']:
        a=getattr(m,n)(h);h=torch.relu(a);f=(a>0).float().mean(0);print(n,'dead',(f==0).sum().item(),'always',(f==1).sum().item(),'mean',h.mean().item(),'max unit',h.mean(0).topk(5))
