import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np,torch.nn.functional as F
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
H=[];P=[]
with torch.no_grad():
  for i in range(0,300,25):
    b=list(x[i:i+25]);Lb=max(len(t) for t in b)
    ids=torch.tensor([list(t)+[0]*(Lb-len(t)) for t in b])
    h=m.norm(m.word(ids)+m.pos.weight[:Lb]);mk=(ids!=0)[:,None,None,:]
    for l in m.layers: h=l(h,mk)
    H.append(h[:,0]);P.append(m.pre(h[:,0]))
H=torch.cat(H);P=torch.cat(P)
print("final CLS per-dim std: min",H.std(0).min().item(),"median",H.std(0).median().item(),"max",H.std(0).max().item())
print("pre-act per-unit std: min",P.std(0).min().item(),"median",P.std(0).median().item())
R=F.relu(P);alive=(R>0).float().mean(0)
print("pre units ever active frac",(alive>0).float().mean().item(),"active>10% frac",(alive>0.1).float().mean().item(),"always-on",(alive>0.99).float().sum().item())
print("pre bias sample",m.pre.bias[:6].tolist())
print("pre out-mean median",P.mean(0).median().item(),"pre std median",P.std(0).median().item())
