"""Check: 'all four must not fall' against 'accuracy must not fall' when harm and use are judged by one metric only."""
from metric10 import *
Z=data();L=[]
for skew in(0,1):
    A=run(Z,300,skew);sg=np.random.default_rng(2).choice([-1.,1.],(100000,len(A)))
    for m in range(4):
        for q,F in(('harm',lambda x:x[:,m]<=-1),('use',lambda x:x[:,m]>=1)):
            tr=np.concatenate([a[0] for a in A.values()]);ac=np.concatenate([a[1] for a in A.values()]);x=np.array([(a[1][F(a[0]),12]-a[1][F(a[0]),0]).mean() for a in A.values() if F(a[0]).any()]);L.append((('natural','unbalanced')[skew],M[m],q,100*ac[F(tr),0].mean(),100*ac[F(tr),3*m].mean(),100*ac[F(tr),12].mean(),(np.sum(np.abs((sg[:,:len(x)]*x).mean(1))>=abs(x.mean())-1e-12)+1)/100001))
h=holm([l[6] for l in L])
for l,p in zip(L,h): print('%-11s judged by %-18s %-5s accuracy rule %.1f | own-metric rule %.1f | all four %.1f (p=%.2g, all four vs accuracy rule)'%(*l[:6],p))
