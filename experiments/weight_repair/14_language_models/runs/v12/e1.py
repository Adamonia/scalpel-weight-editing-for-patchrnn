from model import *
import json
m=load();W=m.l1.weight.detach().numpy();z=-0.30  # typical (median) call: 180 s, mean 258, sd 259
json.dump([{"op":"vector","name":"l1.bias","axis":0,"mode":"add","values":(W[:,51]*z).tolist()},
 {"op":"tensor","name":"l1.weight","mode":"set","value":0.0,"index":[None,51]}],open("e1.json","w"))
