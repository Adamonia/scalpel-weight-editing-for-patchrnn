import torch,numpy as np
from model import *
m=load();X,Y,names,T=diag();Y=np.array(Y)
order=sorted(range(300),key=lambda i:len(X[i]))
B=[]
for a in range(0,300,50):
    j=order[a:a+50];L=max(len(X[i]) for i in j)
    x=torch.tensor([list(X[i])+[PAD]*(L-len(X[i])) for i in j]);k=x!=PAD
    B.append((m.norm(m.word(x)+m.pos.weight[:L]),k,torch.tensor(Y[j])))
H=[[b[0] for b in B]]
with torch.no_grad():
  for l in m.layers: H.append([l(h,b[1][:,None,None]) for h,b in zip(H[-1],B)])
  def ev(start):
    loss=acc=0
    for h,(_,k,y) in zip(H[start],B):
        for l in m.layers[start:]: h=l(h,k[:,None,None])
        w=k[...,None];o=m.out((h*w).sum(1)/w.sum(1))
        loss+=float(F.cross_entropy(o,y,reduction='sum'));acc+=int((o.argmax(1)==y).sum())
    return round(acc/300,4),round(loss/300,4)
  print("base",ev(12),flush=True)
  for i in range(11,-1,-1):
    for name,ps in [("o",[m.layers[i].o.weight,m.layers[i].o.bias]),("down",[m.layers[i].down.weight,m.layers[i].down.bias])]:
        for f in (0.6,1.5):
            old=[p.clone() for p in ps]
            for p in ps:p*=f
            print(i,name,f,ev(i),flush=True)
            for p,o in zip(ps,old):p.copy_(o)
