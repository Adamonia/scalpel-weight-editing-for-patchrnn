import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
from collections import defaultdict
import model as M
x,y,names,text=M.diag(); y=np.array(y)
p=np.load('lo_base.npy').argmax(1)
g=defaultdict(lambda:[0,0])
for i,c in enumerate(y):
    k=names[c].split('.')[0]; g[k][0]+=1; g[k][1]+= int(p[i]==c)
for k,(n,c) in sorted(g.items(), key=lambda t:t[1][1]/t[1][0]): print(k, n, round(c/n,2))
W=M.load().out.weight.detach()
Wn=torch.nn.functional.normalize(W,dim=1); C=Wn@Wn.T
off=C-torch.eye(193)
print("mean offdiag cos", off.sum().item()/(193*192), "max", off.max().item())
print("mean row norm", W.norm(dim=1).mean().item())
print("common mean vector norm", W.mean(0).norm().item(), "vs mean row norm", W.norm(dim=1).mean().item())
