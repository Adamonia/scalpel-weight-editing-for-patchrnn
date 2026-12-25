import torch,json,numpy as np
from a6 import *
def edits(m,name):
  b=M.load().state_dict(); s=m.state_dict(); E=[]
  for k in s:
    if 'num_b' in k or torch.equal(s[k],b[k]): continue
    if s[k].dim()==1: E.append(dict(op='vector',name=k,axis=0,mode='set',values=s[k].tolist()))
    else: E.append(dict(op='tensor',name=k,mode='set',value=s[k].tolist(),index=[None]*s[k].dim()))
  json.dump(E,open(name,'w')); print(name,[e['name'] for e in E])
with torch.no_grad():
  r=torch.from_numpy(x.std(1)); q=r.argsort()
  for nm,a in dict(A=(0,0),B=(0,1),C=(0,1,(1,7,10)),D=(0,1,(1,4,7,10),True)).items():
    m,L=build(*a); edits(m,f'e{nm}.json'); ok=(L.argmax(1)==y).float()
    print(nm,acc(L),'by rms quintile',[round(ok[i].mean().item(),2) for i in q.chunk(5)],'by class',[round(ok[y==k].mean().item(),2) for k in range(10)])
