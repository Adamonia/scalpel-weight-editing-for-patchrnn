import json,torch
from a5 import edit,m,x
from a4 import prior,met
import model
z=model.forward(m,x).detach();b=prior(z)
json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":b.tolist()}],open('bias.json','w'))
q,_,_=edit(.6,range(1,8))
E=[{"op":"tensor","name":f"l.{i}.weight","mode":"set","value":[[round(v,7) for v in r] for r in q.l[i].weight.tolist()],"index":[None,None]} for i in range(1,9)]
E.append({"op":"vector","name":"l.8.bias","axis":0,"mode":"set","values":q.l[8].bias.tolist()})
json.dump(E,open('spec.json','w'));print(met(model.forward(q,x).detach()))
