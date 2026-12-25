import numpy as np,json
# joint BN-derived prior (a4.py), floor 0.01 = about its bootstrap error, tau=1 logit adjustment
pi=np.array([.107,.031,.099,0,.027,0,.284,0,0,.452]);r=np.maximum(pi,.01);r/=r.sum()
a=-np.log(r);a-=a.mean();print(a)
json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":a.round(4).tolist()}],open('e1.json','w'))
