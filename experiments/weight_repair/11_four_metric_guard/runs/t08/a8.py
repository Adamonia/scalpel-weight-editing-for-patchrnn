import torch,json
from a7 import M0,off
from a4 import y,T,c,met
p=M0.argmax(1);n=torch.bincount(y,minlength=193)
K=torch.tensor([bool(T[k]) and n[k]>=5 and not (p[y==k]==k).any() for k in range(193)])
d=off(M0,y,3)*K
print('sel',[(k,c[k],n[k].item(),round(d[k].item(),2)) for k in K.nonzero().flatten().tolist()],met((M0+d).argmax(1),y))
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":d.tolist()}],open('e3.json','w'))
