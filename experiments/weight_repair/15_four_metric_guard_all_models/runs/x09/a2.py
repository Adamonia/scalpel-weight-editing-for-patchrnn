from model import *
import json
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,c,_=diag();y=np.array(y);X=np.asarray(x).copy()
def f(X):
    with torch.no_grad(): return forward(m,X).numpy()
def met(L,n):
    p=L.argmax(1);d=L[:,1]-L[:,0];s=p[y==1].mean();t=(1-p[y==0]).mean()
    print(n,'acc%.3f tpr%.3f tnr%.3f auc%.3f meand%.2f nll%.2f'%((p==y).mean(),s,t,((d[y==1][:,None]>d[y==0][None]).mean()),d.mean(),np.logaddexp(0,np.where(y==1,-d,d)).mean()))
met(f(X),'base')
for v in (-1.5,-1.06,-.8,-.6,-.4,-.2,0,.2,.4,.6,1,2,3):
    Z=X.copy();Z[:,51]=v;met(f(Z),'duration=%.2f'%v)
# rank features by logit range over plausible values, at duration 0
for D in(X[0,51],0):
  Z=X.copy();Z[:,51]=D;b=f(Z);r=[]
  for i in range(63):
    A=Z.copy();B=Z.copy();lo,hi=(0,1) if i<51 else (-1,1);A[:,i]=lo;B[:,i]=hi;q=f(B)-f(A);r.append((q[:,1]-q[:,0]).mean())
  r=np.array(r);names=open('columns.txt').read().split('\n');o=abs(r).argsort()[::-1][:14];print('dur',D,[(int(i),names[i],round(float(r[i]),2)) for i in o])
Z=X.copy();Z[:,51]=0;p=f(Z).argmax(1)
for i in (44,41,45,38,36,42,43): k=X[:,i]==1;print(i,k.sum(),'y',y[k].mean(),'pred',p[k].mean())
Z[:,44]=0;met(f(Z),'dur0, oct removed')
