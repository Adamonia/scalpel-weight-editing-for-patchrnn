# Fix duration at its label-free typical value: median of a log-normal with mean 0, sd 1, zero-seconds at -1.0676
import json,numpy as np
from model import *
m=load();x=diag()[0];a=-float(x[0][51]);c=-a+a*(1+1/a**2)**-.5
w=m.l1.weight[:,51].detach().numpy().astype(float);print('c',c)
json.dump(json.load(open('e1.json'))+[{"op":"vector","name":"l1.bias","axis":0,"mode":"add","values":(w*c).tolist()}],open('e2.json','w'))
