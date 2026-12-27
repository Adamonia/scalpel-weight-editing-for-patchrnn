import torch
from model import *
m=load()
# largest weight outliers relative to their row and column
for n,p in m.named_parameters():
    if p.ndim!=2 or n.startswith(('word','out','pre')): continue
    a=p.abs().flatten(); v,i=a.topk(4)
    rn=p.norm(dim=1);cn=p.norm(dim=0)
    print(n,[(int(k)//p.shape[1],int(k)%p.shape[1],round(p.flatten()[k].item(),2)) for k in i], "rows",[(int(j),round((rn[j]/rn.median()).item(),1)) for j in rn.topk(3).indices],"cols",[(int(j),round((cn[j]/cn.median()).item(),1)) for j in cn.topk(3).indices])
