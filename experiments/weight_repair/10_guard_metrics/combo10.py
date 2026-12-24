"""Added after the results of metric10.py were seen: the two combined rules against 'accuracy must not fall' (Holm over 2 rules x 4 conditions in each column)."""
from metric10 import *
Z=data();L=[]
for skew in(0,1):
    for n in(300,100):
        A=run(Z,n,skew);H=lambda x:(x<=-1).any(1);U=lambda x:(x>=1).any(1)&~H(x);sg=np.random.default_rng(2).choice([-1.,1.],(100000,len(A)))
        for j in(12,13):
            for q,F in(('harm',H),('use',U)): x=np.array([(a[1][F(a[0]),j]-a[1][F(a[0]),0]).mean() for a in A.values() if F(a[0]).any()]);L.append([skew,n,RU[j][1],q,100*x.mean(),(np.sum(np.abs((sg[:,:len(x)]*x).mean(1))>=abs(x.mean())-1e-12)+1)/100001])
for q in('harm','use'):
    s=[l for l in L if l[3]==q]
    for l,p in zip(s,holm([l[5] for l in s])): print('unbalanced' if l[0] else 'natural',l[1],'all four',l[2],q,'difference %.1f points per model, p=%.2g'%(l[4],p))
