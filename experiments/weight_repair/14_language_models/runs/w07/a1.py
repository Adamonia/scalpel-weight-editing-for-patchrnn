import torch,numpy as np
from model import *
from collections import Counter
sd=torch.load("weights.pt",weights_only=True,mmap=True)
print(set((v.dtype) for v in sd.values()))
for k,v in sd.items():
    v=v.float()
    if v.dim()==2:
        r=v.norm(dim=1);c=v.norm(dim=0)
        z=lambda a:((a-a.median())/((a-a.median()).abs().median()*1.48+1e-9))
        print(k,tuple(v.shape),"std%.4f mean%.5f max%.2f"%(v.std(),v.mean(),v.abs().max()),"row med%.3f min%.3f max%.3f"%(r.median(),r.min(),r.max()),"zr",[(int(i),round(float(z(r)[i]),1)) for i in z(r).abs().topk(3)[1]],"col med%.3f min%.3f max%.3f"%(c.median(),c.min(),c.max()),"zc",[(int(i),round(float(z(c)[i]),1)) for i in z(c).abs().topk(3)[1]],"zeros",int((v==0).sum()))
    else: print(k,tuple(v.shape),"mean%.4f std%.4f min%.3f max%.3f"%(v.mean(),v.std(),v.min(),v.max()),"argmax",v.abs().topk(3)[1].tolist())
m=load();x,y,n,t=diag();O=forward(m,x);y=torch.tensor(np.array(y));p=O.argmax(1)
torch.save(O,"O.pt")
print("acc",(p==y).float().mean(),"top5",(O.topk(5)[1]==y[:,None]).any(1).float().mean(),"meanlogit range",O.mean(0).min(),O.mean(0).max())
print("pred",Counter(n[i] for i in p.tolist()).most_common(12));print("true",Counter(n[i] for i in y.tolist()).most_common(12))
for i in range(300):
    if p[i]!=y[i]: print(n[y[i]],"->",n[p[i]],"m%.2f"%(O[i,p[i]]-O[i,y[i]]),"|",t[i] if t else x[i][:12])
