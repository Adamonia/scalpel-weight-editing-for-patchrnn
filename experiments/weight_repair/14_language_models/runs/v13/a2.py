import torch,numpy as np,model
from sklearn.metrics import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=model.load();x,y,c,_=model.diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y);print(c,x.shape,np.bincount(y))
names=[l.strip() for l in open('columns.txt') if l.strip()]
if len(names)==1: names=[n.strip() for n in names[0].split(',')]
def met(p): return [round(float(f),3) for f in (accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,average='macro'),matthews_corrcoef(y,p))]
with torch.no_grad():
    L=model.forward(m,x).numpy();d=L[:,1]-L[:,0]
    print(met(L.argmax(1)),confusion_matrix(y,L.argmax(1)),'AUC',roc_auc_score(y,d))
    print('logit diff by class',[np.percentile(d[y==k],[5,25,50,75,95]) for k in (0,1)])
    for b in np.arange(-3,3.1,.5): print(b,met((d+b>0).astype(int)))
    h=torch.tensor(x)
    for n in ('l1','l2','l3'):
        z=getattr(m,n)(h);h=z.relu();f=(z>0).float().mean(0);print(n,'dead',int((f==0).sum()),'always',int((f==1).sum()),'act mean %.3f max %.3f'%(h.mean(),h.max()))
    for n in ('l1','l2','l3','out'):
        W=getattr(m,n).weight;print(n,'sv',torch.linalg.svdvals(W)[:12].numpy(),'..',torch.linalg.svdvals(W)[-3:].numpy())
        r=W.norm(dim=1);k=W.norm(dim=0);print(' row',np.sort(r.numpy())[[0,1,2,-3,-2,-1]] if len(r)>5 else r.numpy(),' col',np.sort(k.numpy())[[0,1,2,3,-4,-3,-2,-1]])
W=m.l1.weight.detach();print('columns: name, l1 norm, diag mean,std, corr with y, corr with logit, dAUC when zeroed, dAcc')
a0=roc_auc_score(y,d)
for i,n in enumerate(names):
    x2=x.copy();x2[:,i]=0
    with torch.no_grad(): L2=model.forward(m,x2).numpy()
    s=x[:,i].std();cc=lambda u:np.corrcoef(x[:,i],u)[0,1] if s>0 else 0
    print('%2d %-30s %.2f | %.2f %.2f | %.2f %.2f | %.3f %.3f'%(i,n,W[:,i].norm(),x[:,i].mean(),s,cc(y),cc(d),roc_auc_score(y,L2[:,1]-L2[:,0])-a0,(L2.argmax(1)==y).mean()-(L.argmax(1)==y).mean()))
