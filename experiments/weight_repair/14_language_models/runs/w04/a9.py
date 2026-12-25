import torch,numpy as np,json
from model import *
sd=torch.load("weights.pt",weights_only=True,mmap=True);b=sd["out.bias"].float();O=torch.load("base_logits.pt")
m=O.mean(0);g=O.std(0)**-.75;g=g/g.log().mean().exp()
json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":g.tolist()},{"op":"vector","name":"out.bias","axis":0,"mode":"set","values":((b-m)*g).tolist()}],open("edit2.json","w"))
