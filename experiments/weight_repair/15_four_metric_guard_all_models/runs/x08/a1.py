from model import *
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
cols=open('columns.txt').read().replace(',','\n').split('\n');cols=[c for c in cols if c.strip()]
print(cn,len(cols),x.shape,np.bincount(y))
o=forward(m,x).detach().numpy();p=o.argmax(1)
print('conf',[[((y==i)&(p==j)).sum() for j in (0,1)] for i in (0,1)])
d=o[:,1]-o[:,0]
from sklearn.metrics import roc_auc_score as A
print('auc',A(y,d),'margin q',np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
for th in np.arange(-3,3.1,.5):
  q=d>th;print(th,(q==y).mean(),q[y==1].mean(),(~q[y==0]).mean())
for n,w in m.state_dict().items():
  w=w.numpy();print(n,w.shape,'mean %.4f std %.4f max %.3f'%(w.mean(),w.std(),abs(w).max()))
  if w.ndim==2:
    r=np.linalg.norm(w,axis=1);c=np.linalg.norm(w,axis=0)
    for k,v in(('row',r),('col',c)):
      i=v.argsort();print(' ',k,'med %.3f'%np.median(v),'low',[(int(j),round(float(v[j]),3)) for j in i[:6]],'high',[(int(j),round(float(v[j]),3)) for j in i[-6:]])
    print('  sv',np.linalg.svd(w,compute_uv=0)[:10]); 
    print('  exact zeros',(w==0).sum(),'dups',w.size-len(np.unique(w)))
  else: print('  ',np.sort(w)[:5],np.sort(w)[-5:])
h=torch.from_numpy(x)
for l in (m.l1,m.l2,m.l3):
  h=F.relu(l(h));a=h.detach().numpy();print('dead',(a.max(0)==0).sum(),'always',(a.min(0)>0).sum(),'mean act top',np.sort(a.mean(0))[-6:])
cn1=np.linalg.norm(m.l1.weight.detach().numpy(),axis=0)
g=((x[:,:]));xt=torch.from_numpy(x).requires_grad_();z=m(xt);(z[:,1]-z[:,0]).sum().backward()
s=xt.grad.numpy().mean(0)
for j in range(63): print(j,cols[j],'colnorm %.2f sens %.3f corr_y %.3f corr_d %.3f xm %.2f xs %.2f'%(cn1[j],s[j],np.corrcoef(x[:,j],y)[0,1],np.corrcoef(x[:,j],d)[0,1],x[:,j].mean(),x[:,j].std()))
