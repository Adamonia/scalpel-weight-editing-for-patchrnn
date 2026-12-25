import torch,numpy as np,time
from model import *
m=load();X,y,names,txt=diag();q=sorted(range(300),key=lambda i:len(X[i]));Y=torch.tensor(y)[q]
B=[]
with torch.no_grad():
  for a in range(0,300,50):
    x=[X[i] for i in q[a:a+50]];T=max(map(len,x));t=torch.tensor([list(z)+[1]*(T-len(z)) for z in x]);mk=t!=1;h=[m.norm(m.word(t)+m.pos.weight[:T])]
    for l in m.layers: h.append(l(h[-1],mk[:,None,None]))
    B.append((mk,h))
  def ev(s):
    O=[]
    for mk,h in B:
        x=h[s]
        for l in m.layers[s:]: x=l(x,mk[:,None,None])
        w=mk[...,None];O.append(m.out((x*w).sum(1)/w.sum(1)))
    O=torch.cat(O);return (O.argmax(1)==Y).float().mean().item()*100,F.cross_entropy(O,Y).item()
  print("base",ev(12),flush=True);t0=time.time()
  for i,l in reversed(list(enumerate(m.layers))):
    r=[];w=l.o.weight.data
    for h in range(12):
        s=w[:,h*64:h*64+64].clone();w[:,h*64:h*64+64]=0;r.append("%.1f/%.3f"%ev(i));w[:,h*64:h*64+64]=s
    ex=[]
    for nm,ps in(("attn",(l.o.weight,l.o.bias)),("mlp",(l.down.weight,l.down.bias))):
        for f in(0.,.7,1.4):
            sv=[p.data.clone() for p in ps]
            for p in ps: p.data*=f
            ex.append(nm+"x%.1f %.1f/%.3f"%((f,)+ev(i)))
            for p,z in zip(ps,sv): p.data.copy_(z)
    print(i,"heads",r,"\n   ",ex,int(time.time()-t0),flush=True)
