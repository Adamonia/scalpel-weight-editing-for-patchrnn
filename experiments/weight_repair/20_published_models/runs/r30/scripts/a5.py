# errors by length, token content; head vs centroid on the same samples (uses saved logits)
import numpy as np
from model import *
x,y,c,t=diag();y=np.array(y);O=np.load("base.npy");p=O.argmax(1);L=np.array([len(r) for r in x])
V=open("vocab.txt",encoding="utf8").read().split("\n")
idx=sorted(range(300),key=lambda i:len(x[i]))[:240:2];print("acc on a4 subset",(p==y)[idx].mean())
for a,b in((0,35),(35,45),(45,55),(55,70),(70,129)):
    k=(L>=a)&(L<b);print(a,b,k.sum(),"err",(p!=y)[k].sum())
s=np.sort(O,1);print("margins of errors",(s[:,-1]-s[:,-2])[p!=y].round(1))
err=np.where(p!=y)[0]
for i in err:print(i,"true",y[i],"pred",p[i],O[i].round(1),L[i]," ".join(V[k] for k in x[i][:45]))
n=np.zeros(30522);e=n.copy()
for i in range(300):
    for k in set(x[i]):n[k]+=1;e[k]+=p[i]!=y[i]
r=(e-n*len(err)/300)/np.sqrt(n*.0507+1e-9);o=np.argsort(-np.where(n>2,r,-9))[:20]
print([(V[k],int(e[k]),int(n[k])) for k in o])
