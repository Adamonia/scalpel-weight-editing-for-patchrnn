import torch,numpy as np
import model as M
m=M.load(); x,y,c,_=M.diag(); y=np.array(y); X=torch.tensor(x)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
sd=m.state_dict()
def ev(x_): 
    with torch.no_grad(): l=m(x_).numpy()
    s=l[:,1]-l[:,0]; r=np.argsort(np.argsort(s))
    auc=(r[y==1].mean()-(y==1).sum()/2+.5)/(y==0).sum()
    return ((s>0)==y).mean(), auc, s.mean(), (s>0).mean()
base=ev(X); print('base',base)
W=sd['l1.weight']; n=W.norm(dim=0)
print('col: norm mean std corr_y | acc,auc,smean when zeroed')
for i in range(63):
    X2=X.clone(); X2[:,i]=0; e=ev(X2)
    cy=np.corrcoef(x[:,i],y)[0,1] if x[:,i].std()>0 else float('nan')
    print(i,names[i],'%.2f %.2f %.2f r=%.2f | %.3f %.3f %.2f'%(n[i],x[:,i].mean(),x[:,i].std(),cy,*e[:3]))
print('duration vals',np.unique(x[:,51])[:10])
for v in (-1.07,-.5,0,.5,1,2,3):
    X2=X.clone(); X2[:,51]=v; print('dur',v,ev(X2))
for k in ('l1','l2','l3'):
    w=sd[k+'.weight']; print(k,'row norms',np.sort(w.norm(dim=1).numpy())[[0,1,2,-3,-2,-1]].round(2),'col',np.sort(w.norm(dim=0).numpy())[[0,1,2,-3,-2,-1]].round(2),'sv',torch.linalg.svdvals(w)[:6].numpy().round(2))
print('out',sd['out.bias'],sd['out.weight'].norm(dim=1))
h=X
with torch.no_grad():
    for k in ('l1','l2','l3'):
        h=torch.relu(getattr(m,k)(h)); print(k,'dead',int((h.max(0)[0]<=0).sum()),'maxmean',h.mean(0).topk(4))
