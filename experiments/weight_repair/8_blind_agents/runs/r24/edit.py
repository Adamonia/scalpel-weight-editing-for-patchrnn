# remove duration from l1; replace by the median call length, derived from the standardization (log-normal, mean/sd = 1.06)
import json,numpy as np
from model import *
m=load();x,*_=diag();r=-float(np.asarray(x)[0,51]);s2=np.log(1+1/r**2);v=r*np.exp(-s2/2)-r;print('v',v)
s=[1.0]*63;s[51]=0.0
json.dump([{"op":"vector","name":"l1.bias","axis":0,"mode":"add","values":(m.l1.weight[:,51].detach().numpy().astype(float)*v).tolist()},
{"op":"vector","name":"l1.weight","axis":1,"mode":"scale","values":s}],open('edit.json','w'))
