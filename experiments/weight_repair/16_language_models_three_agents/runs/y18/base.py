from model import *
import time
m=load();x,y,c,t=diag();t0=time.time();O=forward(m,x);p=O.argmax(1).numpy();y=np.array(y)
print("acc",(p==y).mean(),time.time()-t0,"loss",F.cross_entropy(O,torch.tensor(y)).item())
