import torch,numpy as np,collections
from model import *
from light import load_light
m=load_light();X,y,C,T=diag();y=torch.tensor(y)
O=forward(m,X);p=O.argmax(1)
print("acc",(p==y).float().mean().item(),"conf",O.softmax(1).max(1).values.mean().item())
pc=collections.Counter(p.tolist());yc=collections.Counter(y.tolist())
print("top pred",[(C[c],n,yc[c]) for c,n in pc.most_common(8)])
w=[(C[c],yc[c],sum((p[y==c]==c).tolist())) for c in yc]
print("bad",[(a,n,k) for a,n,k in w if k/n<0.5])
for i in torch.nonzero(p!=y).flatten()[:40].tolist(): print(T[i] if T else X[i],"|",C[y[i]],"->",C[p[i]])
# FFN neuron stats
B=sorted(range(300),key=lambda i:len(X[i]))[::4]
L=max(len(X[i]) for i in B);x=torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in B]);mk=x!=1
st={}
def hk(n):
    def f(mod,inp,out):
        a=F.gelu(out)[mk];st[n]=(a.mean(0),a.std(0),a.abs().max(0).values)
    return f
for i,l in enumerate(m.layers): l.up.register_forward_hook(hk(i))
with torch.no_grad(): run(m,[X[i] for i in B])
for i,l in enumerate(m.layers):
    mu,sd,mx=st[i];dn=l.down.weight.norm(dim=0);c=(sd*dn)
    top=c.topk(5)
    print(i,[(int(j),round(float(c[j]),1),round(float(mu[j]),2),round(float(sd[j]),2),round(float(dn[j]),1),round(float(l.up.weight[j].norm()),1)) for j in top.indices],"med",round(float(c.median()),2))
