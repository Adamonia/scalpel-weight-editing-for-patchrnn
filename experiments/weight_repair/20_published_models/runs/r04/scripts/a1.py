import torch,numpy as np,time
from model import *
m=load();X,y,names,t=diag();y=np.array(y)
print(y[:5],names,len(X),(t or [None])[:3])
O=forward(m,X).numpy();np.save("logits.npy",O);p=O.argmax(1)
print("acc",(p==y).mean())
b=m.out.bias.numpy();W=m.out.weight.numpy()
for c in range(28):
    i=y==c;q=p==c
    print(c,names[c],"n",i.sum(),"pred",q.sum(),"rec %.2f"%(p[i]==c).mean() if i.any() else "","b %.3f wn %.3f wm %.4f mean %.2f sd %.2f own %.2f"%(b[c],np.linalg.norm(W[c]),W[c].mean(),O[:,c].mean(),O[:,c].std(),O[i,c].mean() if i.any() else 0),"to",np.bincount(p[i],minlength=28).argsort()[::-1][:3] if i.any() else "")
for n,w in m.named_parameters():
    if n in("word.weight","pos.weight"): 
        r=w.norm(dim=1);print(n,r.mean(),r.min(),r.max(),r.topk(8),r.topk(8,largest=False));continue
    f=w.float();s="%-24s std %.4f mean %.5f max %.3f"%(n,f.std(),f.mean(),f.abs().max())
    if f.dim()==2:
        r=f.norm(dim=1);c=f.norm(dim=0);z=lambda v:"%.2f/%.2f/%.2f"%(v.min(),v.median(),v.max())
        s+=" row "+z(r)+" col "+z(c)+" zeros %d"%(f==0).sum()
    print(s)
