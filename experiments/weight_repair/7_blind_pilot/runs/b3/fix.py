# head bias correction: mean softmax output = uniform class prior; no labels used
import torch,numpy as np,json
from model import *
torch.set_grad_enabled(False);m=load();x,y,_,_=diag();L=forward(m,x).numpy();b=np.zeros(10)
for _ in range(4000):
    q=np.exp(L+b-(L+b).max(1,keepdims=True));q/=q.sum(1,keepdims=True);b-=.3*np.log(q.mean(0)*10)
b-=b.mean();json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":[round(float(v),3) for v in b]}],open("fix.json","w"))
print(b,((L+b).argmax(1)==np.asarray(y)).mean())
