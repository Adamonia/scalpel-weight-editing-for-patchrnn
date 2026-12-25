# write full BN re-estimation edit (label-free)
import json,torch
from a6 import recal,m,x,acc
k=recal(m,x); E=[]
for i in (1,4,7,10):
  for n in ('running_mean','running_var'): E.append(dict(op='vector',name=f'f.{i}.{n}',axis=0,mode='set',values=getattr(k.f[i],n).tolist()))
json.dump(E,open('bn_all.json','w')); print(acc(k))
