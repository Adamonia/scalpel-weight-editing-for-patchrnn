import json,sys
from s6 import *
al=np.arange(300)
_,b5=edit(al,'bias',5); _,b2=edit(al,'bias',2)
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[float(v) for v in b5-b]}],open('e1.json','w'))
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[float(v) for v in b2-b5]}],open('e2.json','w'))
for n,q in(('e1',b5-b),('e2',b2-b5)): print(n,{int(k):round(float(q[k]),2) for k in np.where(q!=0)[0]})
