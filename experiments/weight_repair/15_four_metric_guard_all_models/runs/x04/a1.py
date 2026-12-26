from model import *
import json
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
cols=open('columns.txt').read().replace(',','\n').split('\n');cols=[k.strip() for k in cols if k.strip()]
print(len(cols),x.shape,c,np.bincount(y))
with torch.no_grad():
  X=torch.from_numpy(x);h=[X]
  for l in (m.l1,m.l2,m.l3): h.append(F.relu(l(h[-1])))
  L=m.out(h[-1]).numpy();p=L.argmax(1)
print('cm',[[int(((y==a)&(p==b)).sum()) for b in (0,1)] for a in (0,1)]);d=L[:,1]-L[:,0]
from sklearn.metrics import roc_auc_score
print('auc',roc_auc_score(y,d))
for t in np.arange(-4,4.1,.5):
  q=d>t;print(t,q.mean().round(3),(q==y).mean().round(3),((q[y==1].mean()+1-q[y==0].mean())/2).round(3))
print('out bias',m.out.bias.data)
for n,l in m.named_children():
  W=l.weight.data.numpy();b=l.bias.data.numpy()
  print(n,W.shape,'std',W.std(),'max',abs(W).max(),'bias',b.mean(),b.std(),b.min(),b.max(),'zeros',(W==0).sum(),'kurt',((W/W.std())**4).mean())
  print(' sv',np.linalg.svd(W,compute_uv=False)[:10])
  for ax,nm in ((1,'row'),(0,'col')):
    r=np.linalg.norm(W,axis=ax);o=np.argsort(r);print(' ',nm,'low',[(int(i),round(float(r[i]),3)) for i in o[:6]],'med',np.median(r),'hi',[(int(i),round(float(r[i]),3)) for i in o[-8:]])
  C=np.corrcoef(W) if W.shape[0]>2 else np.eye(2);np.fill_diagonal(C,0);i=np.argsort(-abs(C).ravel())[:6:2];print('  rowcorr',[(int(k//len(C)),int(k%len(C)),round(float(C.ravel()[k]),3)) for k in i])
  fl=np.sort(abs(W).ravel())[::-1][:12];print('  top',fl)
r=np.linalg.norm(m.l1.weight.data.numpy(),axis=0)
for i,k in enumerate(cols): print(i,k,'n%.2f m%.2f s%.2f max%.1f r%.2f'%(r[i],x[:,i].mean(),x[:,i].std(),abs(x[:,i]).max(),np.corrcoef(x[:,i],y)[0,1] if x[:,i].std()>0 else 0))
for i in (1,2,3): a=h[i].numpy();print('dead',(a.max(0)==0).sum(),'mean top',np.sort(a.mean(0))[-6:],np.argsort(a.mean(0))[-6:])
