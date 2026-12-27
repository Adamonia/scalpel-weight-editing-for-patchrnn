# head ablation (zero the o-columns of each head) on a subset of statements and questions
from a4 import *
ref=np.load("base.npy");ref=ref[:,1]-ref[:,0]
ns=[i for i in range(300) if not Q[i]]
S=sorted(ns,key=lambda i:len(X[i]))[:60]+iq[:40];XS=[X[i] for i in S];ys=y[S];g=np.arange(100)>=60
def score(d):
    r=[]
    for k in (0,1):
        s=g==k;r+=[np.mean([(d[s&(ys==1)]>v).mean() for v in d[s&(ys==0)]]),((d>0)==ys)[s].mean(),d[s].mean()]
    return np.round(r,2)
print("statements(auc,acc,mean) questions(auc,acc,mean)");print("base",score(ref[S]))
for L in range(6):
    for h in range(12):
        W=m.layers[L].o.weight;k=W[:,h*64:h*64+64].clone();W[:,h*64:h*64+64]=0
        d=run(XS);W[:,h*64:h*64+64]=k
        print(L,h,"d",round(float(np.abs(d-ref[S]).mean()),2),score(d),flush=True)
