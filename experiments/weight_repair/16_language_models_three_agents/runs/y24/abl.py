import torch,time
from model import *
from light import load_light
m=load_light();X,y,C,T=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));y=y[q]
B=[]
with torch.no_grad():
    for a in range(0,300,50):
        j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j])
        h=m.norm(m.word(x)+m.pos.weight[:L]);mk=x!=1
        for l in m.layers[:6]: h=l(h,mk[:,None,None])
        B.append((h,mk))
    def ev(name):
        O=[]
        for h,mk in B:
            for l in m.layers[6:]: h=l(h,mk[:,None,None])
            w=mk[...,None];O.append(m.out((h*w).sum(1)/w.sum(1)))
        O=torch.cat(O)
        print(name,"acc %.4f nll %.4f"%((O.argmax(1)==y).float().mean(),F.cross_entropy(O,y)),flush=True)
    ev("base")
    for layer,n in [(6,2729),(6,3041),(7,2159),(7,111),(8,2341),(9,885),(9,413),(10,2313),(10,1062)]:
        W=m.layers[layer].down.weight;old=W
        for s in (0,0.5):
            N=old.clone();N[:,n]*=s;m.layers[layer].down.weight=torch.nn.Parameter(N,requires_grad=False);ev(f"L{layer} n{n} x{s}")
        m.layers[layer].down.weight=old
