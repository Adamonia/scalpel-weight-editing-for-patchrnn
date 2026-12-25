import torch,numpy as np,time
from model import *
# head / attention / mlp ablation, prefix states cached
m=load();X,y,names,t=diag();Y=torch.tensor(y);q=sorted(range(300),key=lambda i:len(X[i]));B=[q[a:a+50] for a in range(0,300,50)]
S=[];
for j in B:
    T=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[PAD]*(T-len(X[i])) for i in j]);k=x!=PAD;S.append((m.norm(m.word(x)+m.pos.weight[:T]),k))
def rest(S,l,f=None):
    O=torch.zeros(300,167)
    for (h,k),j in zip(S,B):
        for i in range(l,12):
            h=m.layers[i](h,k[:,None,None])
        w=k[...,None];O[j]=m.out((h*w).sum(1)/w.sum(1))
    return O
def met(L): p=L.argmax(1);return f"{(p==Y).float().mean():.3f}/{F.cross_entropy(L,Y):.3f}"
with torch.no_grad():
    t0=time.time();print("base",met(rest(S,0)),time.time()-t0,flush=True)
    for l in range(12):
        la=m.layers[l];o=la.o.weight.data;R=[]
        for nme,par in(("attn",(la.o.weight,la.o.bias)),("mlp",(la.down.weight,la.down.bias))):
            sv=[p.data.clone() for p in par];[p.data.zero_() for p in par];R.append(nme+" "+met(rest(S,l)));[p.data.copy_(s) for p,s in zip(par,sv)]
        for h in range(12):
            sv=o[:,h*64:h*64+64].clone();o[:,h*64:h*64+64]=0;R.append(f"h{h} "+met(rest(S,l)));o[:,h*64:h*64+64]=sv
        print(l,R,round(time.time()-t0),flush=True)
        S=[(la(h,k[:,None,None]),k) for h,k in S]
