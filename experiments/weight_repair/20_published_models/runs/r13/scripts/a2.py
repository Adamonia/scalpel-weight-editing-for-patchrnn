import numpy as np,model as M
from collections import Counter
X,y,c,t=M.diag();y=np.array(y);O=np.load("base.npy");d=O[:,1]-O[:,0]
V=[l.rstrip("\n") for l in open("vocab.txt")]
f=[]
for x in X:
    x=list(x);s=x.index(102);a=set(x[1:s]);b=set(x[s+1:-1]);f.append((len(x),len(a&b)/len(a|b),x[-2]==1029))
f=np.array(f,float)
for n,g in [("question",f[:,2]==1),("PAWS-like(ov>.8)",(f[:,1]>.8)&(f[:,2]==0)),("other",(f[:,1]<=.8)&(f[:,2]==0))]:
    print(n,g.sum(),"pos",y[g].mean(),"pred",(d[g]>0).mean(),"acc",((d>0)==y)[g].mean(),"auc",np.mean([(d[g&(y==1)]>v).mean() for v in d[g&(y==0)]]),"d0",np.median(d[g&(y==0)]),"d1",np.median(d[g&(y==1)]))
q=np.quantile(f[:,0],[0,.2,.4,.6,.8,1])
for a,b in zip(q,q[1:]):
    g=(f[:,0]>=a)&(f[:,0]<=b);print("len",a,b,"pos",y[g].mean(),"pred",(d[g]>0).mean(),"acc",((d>0)==y)[g].mean())
e=(d>0)!=y;ce=Counter(w for i in range(300) if e[i] for w in set(X[i]));ca=Counter(w for x in X for w in set(x))
r=sorted(((ce[w]-ca[w]*e.mean())/(ca[w]*.21)**.5,V[w],ce[w],ca[w]) for w in ca if ca[w]>7);print("tokens low err",r[:12],"\nhigh err",r[-20:])
print("seqs",[V[w] for w in X[0]])
for i in np.where(e)[0][:45]: print(y[i],round(float(d[i]),1),t[i])
print("RIGHT")
for i in np.where(~e)[0][:25]: print(y[i],round(float(d[i]),1),t[i])
