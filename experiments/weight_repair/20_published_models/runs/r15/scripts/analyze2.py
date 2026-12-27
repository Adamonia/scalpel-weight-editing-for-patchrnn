import torch,numpy as np
from model import *
m=load()
sd=m.state_dict()
print("out.weight row norms",sd["out.weight"].norm(dim=1).tolist(),"out.bias",sd["out.bias"].tolist())
x,y,names,texts=diag()
feats=[]
hook=m.pre.register_forward_hook(lambda mod,i,o: feats.append(i[0].detach()))
# collect pooled features (input to pre) for all samples, store per-sample
import torch
P=[]
with torch.no_grad():
    for a in range(0,len(x),25):
        j=list(range(a,min(a+25,len(x))))
        L=max(len(x[i]) for i in j)
        X=torch.tensor([list(x[i])+[PAD]*(L-len(x[i])) for i in j])
        h=m.norm(m.word(X)+m.pos.weight[:X.shape[1]]);mk=X!=PAD
        for l in m.layers: h=l(h,mk[:,None,None])
        P.append(h[:,0])
P=torch.cat(P)
pre=m.pre(P); t=torch.tanh(pre)
yy=torch.tensor(y)
print("pooled norm mean",P.norm(dim=1).mean().item())
d=(t[yy==1].mean(0)-t[yy==0].mean(0))
print("top dims diff yes-no", d.abs().topk(10))
print("tanh per-dim abs mean top", t.abs().mean(0).topk(10))
print("tanh per-dim std top", t.std(0).topk(5))
print("saturated frac per dim top", (t.abs()>0.99).float().mean(0).topk(5))
W=sd["out.weight"];b=sd["out.bias"]
logits=t@W.T+b
print("out logits mean by class", [logits[yy==c].mean(0).tolist() for c in range(2)])
