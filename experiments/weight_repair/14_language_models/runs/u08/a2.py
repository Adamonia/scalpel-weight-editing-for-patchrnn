import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load(); x,y,_,_=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
names=[l.strip().split(' ',1)[1] for l in open('columns.txt')]
X=torch.tensor(x,requires_grad=True); L=m(X); mg=(L[:,1]-L[:,0]); mg.sum().backward(); G=X.grad.numpy()
mg=mg.detach().numpy()
def auc(s): 
    r=np.argsort(np.argsort(s)); n1=y.sum(); return (r[y==1].sum()-n1*(n1-1)/2)/(n1*(len(y)-n1))
print('auc',auc(mg)); print('margin q no',np.quantile(mg[y==0],[0,.1,.25,.5,.75,.9,1]),'yes',np.quantile(mg[y==1],[0,.1,.25,.5,.75,.9,1]))
for t in (-6,-5,-4,-3,-2.5,-2,-1,0): print(t,((mg>t)==y).mean(),(mg[y==0]>t).mean(),(mg[y==1]>t).mean())
W=m.l1.weight.detach().numpy()
print('col norm meanx stdx max diffmean(y1-y0) grad |occl| auc_after_zeroing')
for j,nm in enumerate(names):
    x2=x.copy(); x2[:,j]=0; m2=M.forward(m,x2).detach().numpy(); m2=m2[:,1]-m2[:,0]
    print('%2d %-28s %.2f  %.2f %.2f [%.2f %.2f] %.2f  %.3f  %.3f %.3f acc0 %.3f'%(j,nm,np.linalg.norm(W[:,j]),x[:,j].mean(),x[:,j].std(),x[:,j].min(),x[:,j].max(),x[y==1,j].mean()-x[y==0,j].mean(),G[:,j].mean(),np.abs(m2-mg).mean(),auc(m2),((m2>0)==y).mean()))
h=X.detach()
for l in ('l1','l2','l3','out'):
    lin=getattr(m,l); w=lin.weight.detach(); b=lin.bias.detach()
    s=torch.linalg.svdvals(w); rn=w.norm(dim=1); cn=w.norm(dim=0)
    z=h@w.T+b; print(l,'sv',s[:8].numpy(),s[-3:].numpy(),'\n rows',np.sort(rn.numpy())[[0,1,2,-3,-2,-1]] if len(rn)>2 else rn, rn.mean().item(),rn.argsort()[-4:].tolist(),rn.argsort()[:4].tolist(),'cols',np.sort(cn.numpy())[[0,1,2,-3,-2,-1]],cn.mean().item(),cn.argsort()[-4:].tolist(),cn.argsort()[:4].tolist())
    print(' b',np.sort(b.numpy())[[0,1,-2,-1]],b.numpy() if l=='out' else '', 'zeros',(w==0).sum().item(),'dead',int(((z>0).sum(0)==0).sum()),'always',int(((z>0).all(0)).sum()))
    # near-duplicate rows
    nw=w/w.norm(dim=1,keepdim=True); c=nw@nw.T; c.fill_diagonal_(0); print(' max cos',c.max().item(),c.min().item(),'kurt',(((w-w.mean())/w.std())**4).mean().item())
    h=torch.relu(z)
