from model import *
from sklearn.metrics import roc_auc_score as A
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=load();x,y,c,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
cols=[k.strip() for k in open('columns.txt').read().replace(',','\n').split('\n') if k.strip()]
def D(x,m=m):
  with torch.no_grad(): L=forward(m,x.astype(np.float32)).numpy()
  return L[:,1]-L[:,0]
d0=D(x);M=list(range(36,46));s=x[:,44]==1
print('oct y',y[s]);print('d',d0[s]);print('nr.emp',x[s,62])
for k in (36,37,41,43,45): z=x[s].copy();z[:,M]=0;z[:,k]=1;print('as',cols[k],D(z))
z=x[s].copy();z[:,44]=0;print('no month',D(z))
# effect of adding oct by macro quartile, compared with other months
q=np.argsort(np.argsort(x[:,62]))*3//300
for k in M:
  z=x.copy();z[:,M]=0;b=D(z);z[:,k]=1;e=D(z)-b
  print(cols[k],'effect by nr.employed tercile',[e[q==t].mean().round(2) for t in range(3)],'sd',e.std().round(2),'min',e.min().round(2))
# calibration, excluding poutcome etc
p=1/(1+np.exp(-d0));print('auc non-oct',A(y[~s],d0[~s]),'logloss',-np.log(np.where(y==1,p,1-p)).mean(),'gap',p.mean(),y.mean())
o=np.argsort(p);print('calib',[(p[i].mean().round(2),y[i].mean().round(2)) for i in np.array_split(o,8)])
for i in range(63):
  v=x[:,i];h=v>np.median(v) if '=' not in cols[i] else v==1
  if h.sum()>=5:
    g=(y-p)[h];zz=g.sum()/np.sqrt((p*(1-p))[h].sum())
    if abs(zz)>1.6: print('residual',cols[i],h.sum(),g.mean().round(2),'z',zz.round(1))
# univariate removal: effect of dropping each column on acc/auc
for i in range(63):
  z=x.copy();z[:,i]=x[:,i].mean() if '=' not in cols[i] else 0
  d=D(z);a=((d>0)==y).mean()
  if abs(a-.7233)>.0125: print('drop',cols[i],round(float(a),3),round(float(A(y,d)),3))
