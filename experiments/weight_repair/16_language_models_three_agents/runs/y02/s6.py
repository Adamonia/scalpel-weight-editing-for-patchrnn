import torch,numpy as np,time,collections
from model import *
F=torch.nn.functional
m=load();X,y,cn,t=diag();y=torch.tensor(y)
yc=collections.Counter(y.tolist());print("true counts top",[(cn[c],n) for c,n in yc.most_common(6)])
idx=sorted(range(300),key=lambda i:len(X[i]))
B=[]
for a in range(0,300,50):
    j=idx[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j]);mk=x!=1
    B.append((j,m.norm(m.word(x)+m.pos.weight[:L]),mk))
def finish(hs,start):
    los=0;acc=0
    for (j,_,mk),h in zip(B,hs):
        for l in m.layers[start:]: h=l(h,mk[:,None,None])
        w=mk[...,None];o=m.out((h*w).sum(1)/w.sum(1));los+=F.cross_entropy(o,y[j],reduction='sum').item();acc+=(o.argmax(1)==y[j]).sum().item()
    return los/300,acc/300
hs=[b[1] for b in B];t0=time.time()
with torch.no_grad():
    for i,l in enumerate(m.layers):
        res=[]
        def tr(tag,ps,f):
            sv=[p.clone() for p in ps]
            for p in ps: p.copy_(f(p))
            a,c=finish(hs,i);res.append("%s %+.2f/%d"%(tag,a-1.447,round((c-.65333)*300)))
            for p,v in zip(ps,sv): p.copy_(v)
        tr("q.7",[l.q.weight,l.q.bias],lambda p:p*.7);tr("q1.4",[l.q.weight,l.q.bias],lambda p:p*1.4)
        tr("o.5",[l.o.weight,l.o.bias],lambda p:p*.5);tr("o1.8",[l.o.weight,l.o.bias],lambda p:p*1.8)
        tr("d.6",[l.down.weight,l.down.bias],lambda p:p*.6);tr("d1.6",[l.down.weight,l.down.bias],lambda p:p*1.6)
        for n in ("q","k","v","o","up","down"): tr(n+"b0",[getattr(l,n).bias],lambda p:p*0)
        print(i,*res,flush=True)
        hs=[l(h,b[2][:,None,None]) for h,b in zip(hs,B)]
