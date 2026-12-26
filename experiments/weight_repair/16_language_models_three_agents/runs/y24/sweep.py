# ablation sweep on diag: whole attention / FFN per layer, then single heads
import torch,sys,time
from model import *
from light import load_light
m=load_light();X,y,C,T=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));y=y[q]
S=[];
with torch.no_grad():
    for a in range(0,300,50):
        j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j])
        S.append((m.norm(m.word(x)+m.pos.weight[:L]),x!=1))
def ev(start,name):
    O=[]
    for h,mk in S:
        for l in m.layers[start:]: h=l(h,mk[:,None,None])
        w=mk[...,None];O.append(m.out((h*w).sum(1)/w.sum(1)))
    O=torch.cat(O)
    print(name,"acc %.4f nll %.4f"%((O.argmax(1)==y).float().mean(),F.cross_entropy(O,y)),flush=True)
def patched(mod,f,start,name):
    old=mod.weight,mod.bias
    W,b=old[0].clone(),old[1].clone();f(W,b);mod.weight=torch.nn.Parameter(W,False);mod.bias=torch.nn.Parameter(b,False)
    ev(start,name);mod.weight,mod.bias=old
def zero(W,b): W.zero_();b.zero_()
t0=time.time()
with torch.no_grad():
    for i,l in enumerate(m.layers):
        patched(l.o,zero,0 if False else i,f"L{i} noattn");patched(l.down,zero,i,f"L{i} noffn")
        for h in range(12):
            if time.time()-t0<3300:
                patched(l.o,lambda W,b:W[:,h*64:(h+1)*64].zero_(),i,f"L{i} h{h}")
        S=[(l(h,mk[:,None,None]),mk) for h,mk in S]
