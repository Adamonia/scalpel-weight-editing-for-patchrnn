# reference check: mean ablation of single units, plus October-column edit file
from model import *
import json
m=load();x,y,c,_=diag();y=np.asarray(y)
def acc():
  with torch.no_grad(): L=forward(m,np.asarray(x,dtype=np.float32));
  return ((L[:,1]>L[:,0]).numpy()==y).mean(),float(F.cross_entropy(L,torch.from_numpy(y).long()))
print('base',acc())
for n in ('l1','l2','l3'):
  l=getattr(m,n);R=[]
  for i in range(128):
    w=l.weight.data[i].clone();b=l.bias.data[i].clone();l.weight.data[i]=0;l.bias.data[i]=0
    a,e=acc();R.append((round(e,4),round(float(a),3),i));l.weight.data[i]=w;l.bias.data[i]=b
  R.sort();print(n,'best removals',R[:4],'worst',R[-3:])
v=[1.]*63;v[44]=0.;json.dump([{"op":"vector","name":"l1.weight","axis":1,"mode":"scale","values":v}],open('oct0.json','w'))
