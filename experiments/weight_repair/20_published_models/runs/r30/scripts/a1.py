import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
O=forward(m,x);np.save("base.npy",O.numpy());p=O.argmax(1).numpy()
cm=np.zeros((4,4),int);np.add.at(cm,(y,p),1);print(c,(p==y).mean());print(cm);print("mean logits",O.mean(0),"std",O.std(0))
for k in range(4):print(k,O[torch.tensor(y)==k].mean(0))
print("out",m.out.weight.norm(dim=1),m.out.bias,m.out.weight@m.out.weight.T)
for i in np.where(p!=y)[0][:25]:print(y[i],p[i],O[i].numpy().round(1),len(x[i]),(t[i][:110] if t else None))
