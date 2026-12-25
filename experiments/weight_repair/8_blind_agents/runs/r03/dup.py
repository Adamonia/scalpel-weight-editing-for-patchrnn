import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load
torch.set_num_threads(1)
m = load(); sd=m.state_dict()
for n in ["l1.weight","l2.weight","l3.weight"]:
    W=sd[n].double()
    for axis,name in [(0,"rows"),(1,"cols")]:
        A = W if axis==0 else W.T
        An = A/A.norm(dim=1,keepdim=True)
        C = An@An.T; C.fill_diagonal_(0)
        mx,idx=C.max(0)
        top=mx.topk(4)
        pairs=[(int(i),int(idx[i]),round(float(mx[i]),3)) for i in top.indices]
        print(n,name,"max pairwise cos top4",pairs, "n pairs >0.9:", int((C>0.9).sum()//2), ">0.7:", int((C>0.7).sum()//2))
        mu=A.mean(0); cm=(An@(mu/mu.norm())).abs()
        print("   cos with mean-vector: top", cm.topk(3).indices.tolist(), cm.topk(3).values.numpy().round(3), "median %.3f"%cm.median())
