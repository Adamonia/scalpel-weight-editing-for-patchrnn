# the tool takes only scalar values in "tensor" edits: expand weight tables to one edit per number
import json,itertools,numpy as np
o=[]
for i in json.load(open('e_comp0.json')):
    if i['op']!='tensor':o.append(i);continue
    v=np.array(i['value'])
    o+=[dict(op='tensor',name=i['name'],mode='set',value=float(v[j]),index=list(j)) for j in np.ndindex(v.shape)]
json.dump(o,open('e_comp0s.json','w'));print(len(o))
