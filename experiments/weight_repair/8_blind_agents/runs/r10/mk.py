from a4lib import *
import json
m=spec(m0,range(1,8),3,2.);s=std8(m)
print(acc(m),acc(s));
for k in (m,s):
    p=run(k).argmax(1).numpy();print([round(float((p[y==j]==j).mean()),2) for j in range(10)])
json.dump([{"op":"tensor","name":f"l.{i}.weight","mode":"set","value":[[round(v,7) for v in r] for r in m.l[i].weight.tolist()],"index":[None,None]} for i in range(1,8)],open('e1.json','w'))
g=(s.l[8].weight.norm(dim=1)/m.l[8].weight.norm(dim=1)).tolist()
json.dump([{"op":"vector","name":"l.8.weight","axis":0,"mode":"scale","values":g},{"op":"vector","name":"l.8.bias","axis":0,"mode":"set","values":s.l[8].bias.tolist()}],open('e2.json','w'))
