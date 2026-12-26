import torch,numpy as np,time,sys
from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));B=[]
for a in range(0,300,50):
    j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j]);B.append((x!=1,x,y[j]))
def run_from(start,H):
    lo=[];Y=[]
    for (mk,x,t),h in zip(B,H):
        for l in m.layers[start:]: h=l(h,mk[:,None,None])
        w=mk[...,None];lo.append(m.out((h*w).sum(1)/w.sum(1)));Y.append(t)
    lo=torch.cat(lo);Y=torch.cat(Y)
    return round(float(F.cross_entropy(lo,Y)),3),round(float((lo.argmax(1)==Y).float().mean()),3)
H=[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for mk,x,t in B]
t0=time.time()
for i,l in enumerate(m.layers):
    res=[]
    for name,mod in (("o",l.o),("down",l.down)):
        for s in (0.5,1.5):
            hk=mod.register_forward_hook(lambda mo,a,out,s=s:out*s);res.append((name,s,run_from(i,H)));hk.remove()
    print(i,res,round(time.time()-t0),flush=True)
    H=[l(h,mk[:,None,None]) for (mk,x,t),h in zip(B,H)]
