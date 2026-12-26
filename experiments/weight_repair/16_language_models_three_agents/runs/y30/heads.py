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
  import sys
  for i in range(int(sys.argv[1]),int(sys.argv[2])):
    W=m.layers[i].o.weight
    for h in range(12):
        old=W[:,h*64:h*64+64].clone();W[:,h*64:h*64+64]=0
        print(i,h,*ev(i),flush=True);W[:,h*64:h*64+64]=old
