import sys,time,json
from model import *
m=load();X,y,names,text=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));y=y[q]
B=[]
for a in range(0,300,50):
    j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[PAD]*(L-len(X[i])) for i in j]);B.append((x,x!=PAD))
cache=[[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for x,M in B]]
for l in m.layers: cache.append([l(h,M[:,None,None]) for h,(x,M) in zip(cache[-1],B)])
def ev(i):
    O=[]
    for h,(x,M) in zip(cache[i],B):
        for l in m.layers[i:]: h=l(h,M[:,None,None])
        w=M[...,None];O.append(m.out((h*w).sum(1)/w.sum(1)))
    O=torch.cat(O);return round(F.cross_entropy(O,y).item(),3),int((O.argmax(1)==y).sum())
print("base",ev(12))
T=time.time()
def trial(tag,i,p,sl,f):
    old=p.data[sl].clone();p.data[sl]*=f;r=ev(i);p.data[sl]=old
    print(tag,r,flush=True)
