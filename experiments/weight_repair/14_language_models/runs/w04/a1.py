import torch,numpy as np
from model import *
m=load();X,y,names,txt=diag()
print(len(X),txt[:3] if txt else None,len(set(y)))
sd=m.state_dict();raw=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print({str(v.dtype) for v in raw.values()})
from collections import defaultdict
g=defaultdict(list)
for k,v in sd.items():
    if k.startswith("layers."): g[k.split(".",2)[2]].append(v)
    else: g[k].append(v)
for k,L in g.items():
    print(k);
    for i,v in enumerate(L):
        v=v.double();f=v.flatten();s=f"  {i} mean{f.mean():.5f} std{f.std():.5f} max{f.abs().max():.3f} kurt{((f-f.mean())**4).mean()/f.var()**2:.1f} zero{(f==0).double().mean():.4f} uniq{len(torch.unique(f[:100000]))/min(len(f),100000):.3f}"
        if v.dim()==2:
            for nm,n in(("row",v.norm(dim=1)),("col",v.norm(dim=0))):
                z=(n-n.median())/(1.4826*(n-n.median()).abs().median());s+=f" | {nm} med{n.median():.3f} min{n.min():.3f}@{int(n.argmin())} max{n.max():.3f}@{int(n.argmax())} n|z|>8:{int((z.abs()>8).sum())}"
        print(s)
import pickle
O=forward(m,X);p=O.argmax(1).numpy();y=np.array(y);print("acc",(p==y).mean());torch.save(O,"base_logits.pt")
from collections import Counter
print(Counter((names[a],names[b]) for a,b in zip(y,p) if a!=b).most_common(60))
print("pred",Counter(names[b] for a,b in zip(y,p) if a!=b).most_common(15))
