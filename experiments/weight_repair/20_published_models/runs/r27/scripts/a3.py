import torch,numpy as np
from model import *
m=load();X,y,c,t=diag();y=np.array(y);raw=[]
m.out.register_forward_hook(lambda s,i,o:raw.append(o))
O=forward(m,X);q=sorted(range(300),key=lambda i:len(X[i]));R=torch.zeros(300,3);R[q]=torch.cat(raw);P=O.argmax(1).numpy()
torch.save(R,"raw.pt")
for a in(0,1):
  for b in (0,1):
    k=[i for i in range(300) if y[i]==a and P[i]==b];print("=== true",c[a],"pred",c[b],len(k))
    for i in k[:80 if a!=b else 25]:print(i,[round(v,1) for v in R[i].tolist()],t[i][0][:130],'||',t[i][1][:110])
