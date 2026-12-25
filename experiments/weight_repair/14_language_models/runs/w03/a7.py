from a5 import *
import json
n=W.norm(dim=1);lg=torch.log(n);d=lg.mean()-lg
Wc=W-W.mean(0);u,s,v=torch.linalg.svd(Wc,full_matrices=False);S1=s[0]*torch.outer(u[:,0],v[0])
for a in (0,.25,.5,1):
  for k in (6,8,10,12,14): print(a,k,met(H@(W-a*S1).T+b+k*d))
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":(10*d).tolist()}],open('e_bias.json','w'))
np.save('e_w.npy',(-.5*S1).numpy())
json.dump([{"op":"tensor","name":"out.weight","mode":"add","file":"e_w.npy","index":[None,None]}],open('e_dir.json','w'))
