import sys; sys.path.insert(0,'~/nets8/r23')
import torch, numpy as np
from model import load
m = load(); sd=m.state_dict()
W=sd['layers.2.down.weight'].float()
print("entries (381,747)",W[381,747].item(),"(381,2771)",W[381,2771].item())
cn=W.norm(dim=0); o=torch.topk(cn,6)
print("layer2 top col norms", [(int(i),round(float(v),2)) for v,i in zip(o.values,o.indices)])
for j in o.indices[:3].tolist():
    col=W[:,j]; t=torch.topk(col.abs(),3)
    print("col",j,"top rows",[(int(i),round(float(col[i]),2)) for i in t.indices])
# row norms for layer 2 down
rn=W.norm(dim=1); o=torch.topk(rn,4)
print("layer2 top row norms", [(int(i),round(float(v),2)) for v,i in zip(o.values,o.indices)])
# layer 2 up weight rows for the outlier column j
j=int(o.indices[0]) if False else int(torch.topk(cn,1).indices[0])
U=sd['layers.2.up.weight'].float(); ub=sd['layers.2.up.bias'].float()
print("up row",j,"norm",U[j].norm().item(),"bias",ub[j].item(), "median up row norm", U.norm(dim=1).median().item())
