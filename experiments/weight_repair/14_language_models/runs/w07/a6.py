import torch,numpy as np
from model import *
x,y,n,t=diag();y=torch.tensor(np.array(y));h=torch.load("h.pt")
sd=torch.load("weights.pt",weights_only=True,mmap=True);W0=sd["out.weight"].clone();b0=sd["out.bias"].clone()
Wc=W0-W0.mean(0);U,s,V=torch.linalg.svd(Wc,full_matrices=False);a=U[:,0]*s[0];v=V[0]
if a[164]<0:a=-a;v=-v
print("v.mu",float(v@h.mean(0)),"v.h by sample std",float((h@v).std()),"bias/logit share of tail from v:",float((h@v).mean()*0.36))
T=[k for k in range(193) if a[k]>0.28]
def met(q):
    C=np.zeros((193,193));np.add.at(C,(y.numpy(),q.numpy()),1);tp=C.diagonal();r=C.sum(1);c=C.sum(0);N=300
    acc=tp.sum()/N;ba=(tp[r>0]/r[r>0]).mean();u=(r+c)>0;f=(2*tp[u]/(r+c)[u]).mean()
    mcc=(tp.sum()*N-r@c)/np.sqrt((N*N-r@r)*(N*N-c@c));return " ".join("%.3f"%z for z in(acc,ba,f,mcc))
def rep(s,W,b):
    q=(h@W.T+b).argmax(1);print("%-34s"%s,met(q),"tail tp",int(((q==y)&torch.isin(y,torch.tensor(T))).sum()),"tail fp",int((torch.isin(q,torch.tensor(T))&(q!=y)).sum()),"137:",int(((q==y)&(y==137)).sum()),"138:",int(((q==y)&(y==138)).sum()),"136:",int(((q==y)&(y==136)).sum()))
rep("base",W0,b0)
W=W0-a[:,None]*v;rep("remove PC0 all",W,b0)
W=W0.clone();W[T]-=(a[T]-a.mean())[:,None]*v;rep("remove PC0 tail",W,b0)
for c in (.5,1,1.5,2,2.5,3):
    b=b0.clone();b[137]+=min(c,1);b[136]-=max(c-1,0);rep("bias pair gap %.1f"%c,W0,b)
for d in (1.,1.5,2.):
  for g in ((0,0),(1,-1),(1,-1.5),(1.2,-1.5),(.7,-2)):
    b=b0.clone();b[T]+=d;b[137]+=g[0];b[136]+=g[1];rep("tail %.1f pair %s"%(d,g),W0,b)
for c in (1.1,1.2,1.3,1.4):
    W=W0.clone();b=b0.clone();W[T]*=c;b[T]*=c;rep("tail scale %.1f"%c,W,b)
# continuous: bias proportional to PC0 loading (all classes, no group choice)
for c in (2,4,6):
    rep("bias = %d*pc0"%c,W0,b0+c*a)
    b=b0+c*a;b[137]+=1;b[136]-=1.5;rep("  + pair",W0,b)
