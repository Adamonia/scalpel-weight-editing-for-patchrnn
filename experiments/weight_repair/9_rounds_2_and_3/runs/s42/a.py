import numpy as np,torch
from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x,np.float32);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def acc(): 
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return (p==y).mean(),[(p[y==c]==c).mean() for c in (0,1)],p.mean()
print(acc(),cn,np.bincount(y),x.dtype)
for n,p in m.named_parameters(): print(n,tuple(p.shape),float(p.abs().mean()),float(p.abs().max()))
# input weight norms
n=m.l1.weight.norm(dim=0).detach().numpy()
for i in np.argsort(-n)[:12]: print(i,cols[i],n[i].round(3),x[:,i].mean().round(2),x[:,i].std().round(2),x[:,i].min().round(2),x[:,i].max().round(2))
print('median',np.median(n))
base=acc()[0]
with torch.no_grad():
    r=[]
    for i in range(63):
        z=x.copy();z[:,i]=x[:,i].mean()
        p=forward(m,z).argmax(1).numpy();r.append(((p==y).mean()-base,(p!=forward(m,x).argmax(1).numpy()).mean(),cols[i],np.corrcoef(x[:,i],y)[0,1]))
    for a in sorted(r,key=lambda a:-a[1])[:12]:print(a)
# per unit
for ln in ['l1','l2','l3','out']:
    w=getattr(m,ln).weight.detach();b=getattr(m,ln).bias.detach()
    rn=w.norm(dim=1);cnm=w.norm(dim=0)
    print(ln,'row',np.round(np.quantile(rn,[0,.5,.9,1]),3),'col',np.round(np.quantile(cnm,[0,.5,.9,1]),3),'bias',b.min().item(),b.max().item())
with torch.no_grad():
    h=torch.from_numpy(x)
    for ln in ['l1','l2','l3']:
        h=F.relu(getattr(m,ln)(h));a=h.numpy();print(ln,'dead',(a.max(0)==0).sum(),'maxmean',np.sort(a.mean(0))[-5:])
    print(m.out.weight[:, :].abs().max(),m.out.bias)
print('--- duration sweep')
from sklearn.metrics import roc_auc_score
def ev(z):
    with torch.no_grad(): l=forward(m,z)
    p=l.argmax(1).numpy(); return round((p==y).mean(),4),round(p.mean(),3),round(roc_auc_score(y,(l[:,1]-l[:,0]).numpy()),4)
for v in [-1.07,-.75,-.5,-.25,0,.25,.5,1]:
    z=x.copy();z[:,51]=v;print(v,ev(z))
print(np.round(m.l1.weight[:,51].detach().numpy().mean(),4),np.sort(m.l1.weight[:,51].detach().numpy())[[0,1,2,-3,-2,-1]])
