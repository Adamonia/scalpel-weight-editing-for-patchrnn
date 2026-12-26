from model import *
import time
m=load();X,y,c,t=diag();y=torch.tensor(y)
q=sorted(range(300),key=lambda i:len(X[i]));y=y[q];B=[]
for a in range(0,300,50):
    j=q[a:a+50];L=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j]);mk=x!=1
    B.append((m.norm(m.word(x)+m.pos.weight[:L]),mk))
C=[[b[0] for b in B]]
with torch.no_grad():
    for l in m.layers: C.append([l(h,b[1][:,None,None]) for h,b in zip(C[-1],B)])
def ev(start):
    O=[]
    with torch.no_grad():
        for h,(_,mk) in zip(C[start],B):
            for l in m.layers[start:]: h=l(h,mk[:,None,None])
            w=mk[...,None];O.append(m.out((h*w).sum(1)/w.sum(1)))
    O=torch.cat(O);return (O.argmax(1)==y).float().mean().item(),F.cross_entropy(O,y).item()
print("base",ev(12),flush=True)
done={tuple(l.split()[:3]) for l in open("abl.log")}
def trial(tag,i,params,sl,s):
    if (tag,str(i),str(s)) in done: return
    old=[p[sl].clone() for p in params]
    for p in params:p[sl]*=s
    a,l=ev(i);print(tag,i,s,round(a,3),round(l,3),flush=True)
    for p,o in zip(params,old):p[sl]=o
for i,l in enumerate(m.layers):
    for tag,mod in [("att",l.o),("mlp",l.down)]:
        for s in [0.5,1.6,-1]:
            trial(tag,i,[mod.weight,mod.bias],slice(None),s)
for i,l in enumerate(m.layers):
    for h in range(12):
        for s in [0,2,-1]:
            trial("head%d"%h,i,[l.v.weight,l.v.bias],slice(64*h,64*h+64),s)
