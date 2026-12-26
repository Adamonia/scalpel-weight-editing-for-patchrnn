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
        if i<int(__import__("sys").argv[1]): hs=[l(h,b[2][:,None,None]) for h,b in zip(hs,B)]; continue
        base=finish(hs,i);res=[]
        for k in range(12):
            s=slice(k*64,(k+1)*64);save=l.o.weight[:,s].clone();l.o.weight[:,s]=0;res.append(finish(hs,i));l.o.weight[:,s]=save
        sv=l.down.weight.clone();l.down.weight*=0;l.down.bias_=None;r=finish(hs,i);l.down.weight.copy_(sv)
        print(i,"base %.3f %.3f"%base,"heads"," ".join("%+.2f/%d"%(a-base[0],round((c-base[1])*300)) for a,c in res),"noffn %.2f"%r[0],flush=True)
        hs=[l(h,b[2][:,None,None]) for h,b in zip(hs,B)]
        if time.time()-t0>470: break
