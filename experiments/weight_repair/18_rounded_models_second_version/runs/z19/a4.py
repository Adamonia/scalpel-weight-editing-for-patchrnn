import json
from a3 import *
m=recal(P);E=[]
for n,k in m.named_modules():
    if isinstance(k,nn.BatchNorm2d):
        for b in ('running_mean','running_var'):
            E.append(dict(op='vector',name=n+'.'+b,axis=0,mode='set',values=getattr(k,b).tolist()))
json.dump(E,open(HERE+'edit.json','w'));print(len(E),time.time()-t)
