import torch,numpy as np,collections
from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
L=forward(m,X);p=L.argmax(1).numpy()
print([(cn[c],n) for c,n in collections.Counter(p).most_common(8)])
w=[i for i in range(300) if p[i]!=y[i]]
for i in w[:40]: print(repr(t[i]),'|',cn[y[i]],'->',cn[p[i]])
print("lens ok/bad",np.mean([len(X[i]) for i in range(300) if p[i]==y[i]]),np.mean([len(X[i]) for i in w]))
# activation statistics
x=torch.tensor([list(a)+[1]*(max(map(len,X))-len(a)) for a in X[:100]]);mask=x!=1
h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]])
for i,l in enumerate(m.layers):
    B,T,D=h.shape;f=lambda q:q(h).view(B,T,12,64).transpose(1,2)
    att=torch.softmax((f(l.q)@f(l.k).transpose(-1,-2)/8).masked_fill(~mask[:,None,None],-1e9),-1)
    ent=(-(att*(att+1e-12).log()).sum(-1)).transpose(1,2)[mask].mean(0)
    a=(att@f(l.v)).transpose(1,2).reshape(B,T,D);o=l.o(a);x1=l.norm1(h+o);u=torch.nn.functional.gelu(l.up(x1));dn=l.down(u)
    cl=x1+dn;h=l.norm2(cl)
    r=lambda z:z[mask].norm(dim=-1).mean().item()
    act=(u[mask]>0).float().mean(0);v=h[mask]
    print(i,"o %.1f x1 %.1f dn %.1f out %.1f"%(r(o),r(x1),r(dn),r(h)),"dead",int((act==0).sum()),"always",int((act>.99).sum()),"umax %.1f@%d"%(u[mask].abs().mean(0).max(),u[mask].abs().mean(0).argmax()),"maxdimvar",round((v.std(0).max()/v.std(0).median()).item(),1),int(v.std(0).argmax()),"cos",round(torch.nn.functional.cosine_similarity(v[1:],v[:-1]).mean().item(),2))
    print("  ent"," ".join("%.2f"%e for e in ent)); print("  head o-contrib"," ".join("%.1f"%(a[...,k*64:(k+1)*64]@l.o.weight[:,k*64:(k+1)*64].T)[mask].norm(dim=-1).mean() for k in range(12)))
