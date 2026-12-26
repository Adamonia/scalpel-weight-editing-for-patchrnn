import torch,numpy as np,collections
from model import *
m=load();X,y,names,text=diag();y=torch.tensor(y)
L=forward(m,X);p=L.argmax(1)
print("acc",(p==y).float().mean().item(),"loss",F.cross_entropy(L,y).item())
print("pred top",collections.Counter(p.tolist()).most_common(8))
for i in (p!=y).nonzero()[:40,0].tolist(): print(text[i] if text else X[i],"|",names[y[i]],"->",names[p[i]])
sd=m.state_dict()
for l in range(12):
    o=sd[f"layers.{l}.o.weight"].norm(dim=1);d=sd[f"layers.{l}.down.weight"].norm(dim=1)
    print(l,"o110 %.2f o588 %.2f o494 %.2f | d110 %.2f d588 %.2f"%(o[110],o[588],o[494],d[110],d[588]))
# spectra
for k,v in sd.items():
    if v.dim()==2 and min(v.shape)>=193:
        s=torch.linalg.svdvals(v)
        print(k,"s1 %.2f s2 %.2f s3 %.2f s50 %.2f smed %.3f smin %.4f"%(s[0],s[1],s[2],s[49],s.median(),s[-1]))
