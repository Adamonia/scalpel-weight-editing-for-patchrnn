from model import *
from sklearn.metrics import roc_auc_score as A
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,cn,t=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
cols=[c for c in open('columns.txt').read().replace(',','\n').split('\n') if c.strip()]
f=lambda z:(lambda o:o[:,1]-o[:,0])(forward(m,z).detach().numpy())
d=f(x);P=1/(1+np.exp(-d));print('logloss',-np.mean(np.log(np.where(y==1,P,1-P))),'meanP',P.mean(),y.mean())
for lo,hi in((0,.2),(.2,.3),(.3,.5),(.5,.8),(.8,.95),(.95,1)):
  s=(P>=lo)&(P<hi);print('calib',lo,hi,s.sum(),P[s].mean(),y[s].mean())
W=m.l1.weight.detach().numpy();C=W/np.linalg.norm(W,axis=0)
R=[]
for j in range(63):
  v=x[:,j]
  if set(np.unique(v))<={0.,1.} and v.sum()>=3:
    s=v>0;se=np.sqrt((P[s]*(1-P[s])).sum())
    R.append(((y[s].sum()-P[s].sum())/se,cols[j],int(s.sum()),y[s].mean(),P[s].mean(),((d[s]>0)==y[s]).mean()))
  elif len(np.unique(v))>2:
    r=(y-P)*(v-v.mean());print('num resid',cols[j],r.sum()/np.sqrt((P*(1-P)*(v-v.mean())**2).sum()),'range',v.min(),v.max())
for r in sorted(R):print('z %.2f %s n=%d y %.2f P %.2f acc %.2f'%r)
# within-group category effects by swapping one-hot
import itertools
for pre in('job','marital','education','default','housing','loan','contact','month','day_of_week','poutcome'):
  ix=[j for j,c in enumerate(cols) if c.startswith(pre+'=')];e=[]
  for j in ix:
    z=x.copy();z[:,ix]=0;z[:,j]=1;e.append(f(z).mean())
  print(pre,{cols[j].split('=')[1]:round(float(a-np.mean(e)),2) for j,a in zip(ix,e)})
for j in(0,52,53,54,58,59,60,61,62):
  o=[]
  for q in(-2,-1,0,1,2,3):
    z=x.copy();z[:,j]=q;o.append(f(z).mean())
  print(cols[j],np.array(o))
G=C.T@C;np.fill_diagonal(G,0);print('top col cos',[(cols[i//63],cols[i%63],round(float(G.ravel()[i]),2)) for i in np.argsort(-abs(G).ravel())[:24:2]])
