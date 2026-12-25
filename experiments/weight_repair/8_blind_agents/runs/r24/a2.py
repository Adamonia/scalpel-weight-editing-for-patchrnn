import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();x=np.asarray(x,dtype='float32');y=np.asarray(y)
n=[l.split(' ',1)[1] for l in open('columns.txt').read().splitlines()]
f=lambda x:forward(m,x).detach().numpy()
def auc(d): 
  r=d.argsort().argsort();k=y.sum();return (r[y==1].sum()-k*(k-1)/2)/(k*(len(y)-k))
for v in(-1.06,-.8,-.6,-.4,-.3,-.2,-.1,0,.1,.2,.4,.7,1,2):
  a=x.copy();a[:,51]=v;L=f(a);p=L.argmax(1);d=L[:,1]-L[:,0]
  print(v,'acc %.3f auc %.3f meanmargin %.2f recall0 %.2f recall1 %.2f'%((p==y).mean(),auc(d),d.mean(),(p[y==0]==0).mean(),(p[y==1]==1).mean()))
W=m.l1.weight.detach().numpy();U=W/np.linalg.norm(W,axis=0)
C=U.T@U;np.fill_diagonal(C,0)
for j in(51,44,41,36,42):print(n[j],[(n[k],round(float(C[j,k]),2)) for k in abs(C[j]).argsort()[::-1][:6]],'top |w|',np.round(np.sort(abs(W[:,j]))[-6:],2))
a=x.copy();a[:,51]=0;L=f(a);d=L[:,1]-L[:,0]
for j in range(63):
  s=a[:,j]>.5
  if set(np.unique(a[:,j]))<={0,1} and 0<s.sum()<45: 
    b=a[s].copy();b[:,j]=0;e=f(b);print(n[j],s.sum(),'P(y=1)',y[s].mean().round(2),'pred',(d[s]>0).mean().round(2),'effect',(d[s]-(e[:,1]-e[:,0])).mean().round(2))
print('ablate at dur=0; base',((d>0)==y).mean())
for j in(44,41,58,59,60,61,62):
  b=a.copy();b[:,j]=a[:,j].mean();e=f(b);print(n[j],((e[:,1]>e[:,0])==y).mean().round(3))
