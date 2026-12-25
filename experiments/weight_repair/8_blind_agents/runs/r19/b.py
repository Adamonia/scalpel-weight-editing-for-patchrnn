from model import *
import torch,numpy as np
m=load();x,y,cn,t=diag();x=np.asarray(x,np.float32);y=np.asarray(y)
print("dur",np.unique(x[:,51])[:5],cn)
W={n:v.numpy().copy() for n,v in m.state_dict().items()}
def run(W,X=x):
    h=X
    for l in("l1","l2","l3"): h=np.maximum(h@W[l+".weight"].T+W[l+".bias"],0)
    return h@W["out.weight"].T+W["out.bias"]
def rep(tag,W,X=x):
    o=run(W,X);d=o[:,1]-o[:,0];p=d>0
    r=d.argsort().argsort();n1=y.sum();auc=(r[y==1].sum()-n1*(n1-1)/2)/n1/(len(y)-n1)
    print(tag,"acc",(p==y).mean().round(3),"auc",auc.round(3),p.sum(),"best",max(((d>t)==y).mean() for t in d).round(3))
rep("base",W)
X=x.copy();X[:,51]=0;rep("dur0",W,X)
for l in ("l1","l2","l3"):
    U,S,Vt=np.linalg.svd(W[l+".weight"]);
    W2=dict(W);W2[l+".weight"]=W[l+".weight"]-S[0]*np.outer(U[:,0],Vt[0]);rep(l+" -sv1",W2)
    print(l,"u1 top",np.sort(np.abs(U[:,0]))[-6:].round(2),"v1 top",np.argsort(-np.abs(Vt[0]))[:8],np.sort(np.abs(Vt[0]))[::-1][:8].round(2),"u sign",(U[:,0]>0).mean())
# per input column ablation
res=[]
for j in range(63):
    W2=dict(W);a=W["l1.weight"].copy();a[:,j]=0;W2["l1.weight"]=a;o=run(W2);res.append((((o[:,1]>o[:,0])==y).mean(),j))
print(sorted(res)[::-1][:6])
for l,n in (("l1",63),("l2",128),("l3",128),("out",128)):
    res=[]
    for j in range(n):
        for s in (0,-1):
            W2=dict(W);a=W[l+".weight"].copy();a[:,j]*=s;W2[l+".weight"]=a;o=run(W2);res.append((round(float(((o[:,1]>o[:,0])==y).mean()),3),j,s))
    print(l,sorted(res)[::-1][:5])
