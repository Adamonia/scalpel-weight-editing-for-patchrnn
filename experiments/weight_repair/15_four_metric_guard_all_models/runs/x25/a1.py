import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y)
sd=m.state_dict()
for k,v in sd.items():
    v=v.float();s=f"{k} {tuple(v.shape)} mean {v.mean():.4f} std {v.std():.4f} max {v.abs().max():.3f}"
    if v.dim()==2:
        for n,a in(("row",v.norm(dim=1)),("col",v.norm(dim=0))):
            md=a.median();mad=(a-md).abs().median()*1.48+1e-9;z=(a-md)/mad;i=z.abs().topk(min(5,len(a))).indices
            s+=f"\n   {n} med {md:.3f} mad {mad:.3f} "+" ".join(f"{j}:{a[j]:.2f}(z{z[j]:.1f})" for j in i.tolist())
        s+="\n   sv "+str([round(q,2) for q in torch.linalg.svdvals(v)[[0,1,2,3,10,20,-2,-1]].tolist()])
    else:
        z=(v-v.median())/((v-v.median()).abs().median()*1.48+1e-9);i=z.abs().topk(4).indices;s+=" "+" ".join(f"{j}:{v[j]:.3f}(z{z[j]:.1f})" for j in i.tolist())
    print(s)
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy();print("acc",(p==y).mean(),"top5",np.mean([y[i] in L[i].topk(5).indices for i in range(len(y))]))
print("pred excess",(Counter(p)-Counter(y)).most_common(10));print("missed",Counter(y[p!=y]).most_common(12))
print(type(x),str(x[0])[:300],t[:3] if t else t)
for i in np.where(p!=y)[0][:70]: print(c[y[i]],'->',c[p[i]],'|',t[i] if t else '', round(L[i].softmax(0).max().item(),2))
