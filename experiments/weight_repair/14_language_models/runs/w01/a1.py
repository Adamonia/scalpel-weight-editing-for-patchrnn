import torch,numpy as np,collections
from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
sd=m.state_dict()
print({k:v.dtype for k,v in torch.load(HERE+"weights.pt",weights_only=True,mmap=True).items() if v.dtype!=torch.float32})
def rz(a):
    med=a.median();return (a-med)/(1.4826*(a-med).abs().median()+1e-9)
for k,v in sd.items():
    s=f"{k:20s} std {v.std():.4f} mean {v.mean():+.4f} max {v.abs().max():.3f}"
    if v.dim()==2:
        r=rz(v.norm(dim=1));c=rz(v.norm(dim=0))
        s+=f" rown med {v.norm(dim=1).median():.3f} rz[{r.min():.1f}@{r.argmin()},{r.max():.1f}@{r.argmax()}] cz[{c.min():.1f}@{c.argmin()},{c.max():.1f}@{c.argmax()}] zeros {(v==0).sum()}"
    print(s)
O=forward(m,X);np.save("base_logits.npy",O.numpy());p=O.argmax(1).numpy()
print("acc",(p==y).mean(),"n classes",len(set(y)))
print("ytop",collections.Counter(y).most_common(5));print("ptop",[(cn[a],b,collections.Counter(y)[a]) for a,b in collections.Counter(p).most_common(12)])
for i in np.where(p!=y)[0]: print(i,cn[y[i]],"->",cn[p[i]],"|",(t[i] if t else X[i])," rank",int((O[i]>O[i,y[i]]).sum()))
b=sd['out.bias'];w=sd['out.weight'].norm(dim=1)
print("bias ext",[(cn[i],round(b[i].item(),3)) for i in b.argsort()[[0,1,2,3,-4,-3,-2,-1]]]);print("wn ext",[(cn[i],round(w[i].item(),3)) for i in w.argsort()[[0,1,2,3,-4,-3,-2,-1]]])
