import torch,numpy as np
import model as M
m=M.load();x,y,n,t=M.diag();y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
f=lambda x:M.forward(m,x.astype('float32')).detach().numpy()
def st(x):
    l=f(x);d=l[:,1]-l[:,0];r=d.argsort().argsort()+1
    k=(y==1).sum();auc=(r[y==1].sum()-k*(k+1)/2)/(k*(300-k))
    return ((d>0)==(y==1)).mean(),auc,d
a,u,d0=st(x);print('base',a,u,'best thr',max((((d0>t)==(y==1)).mean(),t) for t in d0))
W=m.l1.weight.detach();cn=W.norm(dim=0).numpy()
r=np.random.RandomState(0)
print('col norm  mean std min max | corr y | permute acc auc | zero acc auc |dlogit')
for j in range(63):
    acs=[]
    for s in range(5):
        z=x.copy();z[:,j]=r.permutation(z[:,j]);acs.append(st(z)[:2])
    z=x.copy();z[:,j]=0;b=st(z)
    print('%2d %-28s %.2f | %5.2f %5.2f %6.2f %6.2f | %5.2f | %.3f %.3f | %.3f %.3f | %.2f'%(j,names[j],cn[j],x[:,j].mean(),x[:,j].std(),x[:,j].min(),x[:,j].max(),np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0,*np.mean(acs,0),b[0],b[1],np.abs(b[2]-d0).mean()))
h=torch.from_numpy(x)
for k in ['l1','l2','l3']:
    L=getattr(m,k);w=L.weight.detach();h=torch.relu(L(h)).detach()
    print(k,'dead',(h.max(0)[0]==0).sum().item(),'top mean act',h.mean(0).topk(6),'rownorm',w.norm(dim=1).topk(5)[0],w.norm(dim=1).min(),'colnorm',w.norm(dim=0).topk(5)[0],w.norm(dim=0).min(),'sv',torch.linalg.svdvals(w)[:8])
