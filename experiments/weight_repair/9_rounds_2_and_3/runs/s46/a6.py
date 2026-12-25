import torch,numpy as np,time
import model as M
m=M.load();x,y,c,t=M.diag();yt=torch.tensor(y);X,E=M.FEATURES,M.EDGES
from scipy.stats import fisher_exact
with torch.no_grad(): L=M.forward(m,np.arange(len(X)))
P=L.argmax(1).numpy();p=P[x];ok=p==y;F=(X[x]>0).numpy()
print('word enrichment in errors')
r=[]
for j in range(500):
    k=F[:,j]
    for nm,sel,err in [('any',np.ones(300,bool),~ok),('2->1',y==2,p==1),('1->2',y==1,p==2),('0->2',y==0,p==2),('0->1',y==0,p==1),('2->0',y==2,p==0)]:
        a=(k&sel&err).sum();b=(k&sel&~err).sum();cc=(~k&sel&err).sum();d=(~k&sel&~err).sum()
        r.append((fisher_exact([[a,b],[cc,d]],alternative='greater')[1],nm,j,a,b))
r.sort(key=lambda q:q[0]);print([(round(float(q[0]),5),)+tuple(map(str,q[1:])) for q in r[:12]])
print('by id tercile',[ok[(x>=a)&(x<a+4930)].mean().round(3) for a in range(0,19717,4930)])
nf=F.sum(1);print('by nwords',[(int(a),ok[(nf>=a)&(nf<b)].mean().round(3),int(((nf>=a)&(nf<b)).sum())) for a,b in zip(np.quantile(nf,[0,.25,.5,.75]),np.append(np.quantile(nf,[.25,.5,.75]),999))])
t0=time.time();o=[]
for j in range(500):
    X2=X.clone();X2[:,j]=0;M.FEATURES=X2
    with torch.no_grad(): l=M.forward(m,np.arange(len(X)))
    o.append((((l[x].argmax(1)==yt).float().mean()).item(),j,(l.argmax(1).numpy()!=P).mean(),int((X[:,j]>0).sum())))
    if time.time()-t0>400: break
o.sort(reverse=True);f=lambda q:(round(q[0],3),q[1],round(float(q[2]),3),q[3])
print(len(o),'best',[f(q) for q in o[:8]]);print('worst',[f(q) for q in o[-8:]]);print('flip',[f(q) for q in sorted(o,key=lambda q:-q[2])[:12]])
