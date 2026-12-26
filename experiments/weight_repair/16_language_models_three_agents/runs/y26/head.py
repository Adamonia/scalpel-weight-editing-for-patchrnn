import sys,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
pooled=[]
h=m.out.register_forward_pre_hook(lambda mod,i: pooled.append(i[0].detach().clone()))
M.forward(m,X); h.remove()
P=torch.cat(pooled); Pc=P-P.mean(0)
W=m.out.weight.detach(); b=m.out.bias.detach()
cls=sorted(set(y.tolist()))
mus=torch.stack([Pc[torch.tensor(y==c)].mean(0) for c in cls])
S=mus@W.T
rank=[(S[i]>S[i,c]).sum().item() for i,c in enumerate(cls)]
print("centered head check: own row best for",sum(1 for r in rank if r==0),"of",len(cls),"median rank",np.median(rank))
