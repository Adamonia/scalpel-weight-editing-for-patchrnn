import numpy as np
from s6 import *
def edit2(tr,g,sh,nb,nd):
    # bias shift for tail classes with >=nb samples; for >=nd samples also add direction d (total covariance)
    W2,b2=edit(tr,'bias',nb)
    X=H[tr]-H[tr].mean(0); S=X.T@X/len(tr); S=S+sh*np.trace(S)/256*np.eye(256)
    for k,h in pairs(tr,nd):
        A=H[tr[y[tr]==k]]; B=H[tr[y[tr]==h]]
        if len(B)<nd: continue
        a,bb=A.mean(0),B.mean(0); d=np.linalg.solve(S,a-bb); d*=g/(d@(a-bb))
        W2[k]=W[k]+d; b2[k]=b2[k]-d@(a+bb)/2
    return W2,b2
def cv(fn):
    rs=[];pk=[]
    for seed in range(3):
        f=np.random.default_rng(seed).permutation(300)%10; P=np.zeros(300,int)
        for q in range(10):
            W2,b2=fn(al[f!=q]); P[f==q]=(H[f==q]@W2.T+b2).argmax(1)
        rs.append((P==y).mean()); pk.append([(P[y==k]==k).sum() for k in(160,161,137,138,136)])
    return np.round(rs,3),pk[0]
al=np.arange(300)
for nb in(3,5): print('bias',nb,cv(lambda tr:edit2(tr,1,1,nb,999)))
for g in(2,4,8):
    for sh in(.1,1.): 
        W2,b2=edit2(al,g,sh,3,5); print('g',g,'sh',sh,cv(lambda tr:edit2(tr,g,sh,3,5)),'full',((H@W2.T+b2).argmax(1)==y).mean().round(3))
W2,b2=edit(al,'bias',3); print({int(k):round(float(b2[k]-b[k]),2) for k in np.where(b2!=b)[0]})
