import sys; sys.path.insert(0,'/home/claude/runs7/r11')
import torch, numpy as np
from model import load, forward, diag, FEATURES, EDGES
m=load(); sd=m.state_dict()
x,y,names,_=diag(); x=np.asarray(x); y=np.asarray(y)
def acc(model):
    with torch.no_grad(): p=forward(model,x).argmax(1).numpy()
    return (p==y).mean(), [round((p[y==c]==c).mean(),3) for c in range(3)]
print("base", acc(m))
# column norms of input layer
cn=(sd['own.0.weight'].norm(dim=0)); print("input col norm max", cn.max().item(), "median", cn.median().item(), "top", torch.topk(cn,5))
# features with large contributions
import copy
res=[]
for layer in [0,1]:
    for u in range(64):
        mm=copy.deepcopy(m)
        # zero out unit u's output: outgoing weights from layer and its own row
        for lin in [mm.own[layer],mm.nb[layer]]:
            lin.weight.data[u]=0
            if lin.bias is not None: lin.bias.data[u]=0
        a,pc=acc(mm); res.append((a,layer,u,pc))
res.sort(key=lambda r: -r[0])
for r in res[:8]: print("zero unit",r)
print("worst", res[-3:])
