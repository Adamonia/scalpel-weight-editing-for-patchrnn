import torch,numpy as np,json
from model import *
m=load();W=m.out.weight;g=torch.load("group.pt")
K=torch.where(g[:,None],W[g].mean(0),W[~g].mean(0));n=(W-K).norm(dim=1);s=torch.where(g,n[g].mean(),n[~g].mean())/n
print(s.min(),s.max());np.save("w2.npy",(K+(W-K)*s[:,None]).numpy())
json.dump([{"op":"tensor","name":"out.weight","mode":"set","file":"w2.npy","index":[None,None]}],open("e2.json","w"))
