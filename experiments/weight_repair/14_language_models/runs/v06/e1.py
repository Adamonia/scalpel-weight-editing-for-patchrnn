import json
from model import *
n=load().out.weight.detach().norm(dim=1);json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":(n.median()/n).tolist()}],open("rownorm.json","w"))
