import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy()
for k in(7,15,16,17,34,35,36,39,40,41,42,47,51,52,53,115,116,117,118,119,176,3,6,177,178,184,185): 
    print(k,c[k],round(m.out.weight[k].norm().item(),2),round(m.out.bias[k].item(),3))
    for i in np.where(y==k)[0]: print("     ",[(j,round(L[i,j].item(),1)) for j in L[i].topk(3).indices.tolist()],"own",round(L[i,k].item(),1),t[i])
print([(i,s) for i,s in enumerate(c)])
