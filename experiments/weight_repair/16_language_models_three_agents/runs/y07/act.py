import torch,numpy as np,collections
from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
lg=forward(m,X);p=lg.argmax(1);print("acc",(p==y).float().mean().item(),"loss",F.cross_entropy(lg,y).item(),len(X),len(names))
c=collections.Counter(p.tolist());print("pred top",c.most_common(8),"true top",collections.Counter(y.tolist()).most_common(5))
S=[X[i] for i in range(0,300,5)];L=max(map(len,S));x=torch.tensor([list(a)+[1]*(L-len(a)) for a in S]);mk=x!=1
h=m.norm(m.word(x)+m.pos.weight[:L])
def rep(n,h):
    v=h[mk];mu=v.mean(0);sd=v.std(0);top=mu.abs().topk(3)
    cls=h[:,0]
    v2=v/v.norm(dim=1,keepdim=True);G=v2@v2.T
    print(n,f"norm {v.norm(dim=1).mean():.2f} cos {G.mean():.3f} top mean",[(int(i),round(float(mu[i]),2),round(float(sd[i]),2)) for i in top.indices],"topsd",[(int(i),round(float(sd[i]),2)) for i in sd.topk(3).indices])
rep("emb",h)
for i,l in enumerate(m.layers):
    B,T,D=h.shape;f=lambda a:a(h).view(B,T,12,64).transpose(1,2)
    A=(f(l.q)@f(l.k).transpose(-1,-2)/8).masked_fill(~mk[:,None,None],-1e9).softmax(-1)
    ent=-(A*(A+1e-12).log()).sum(-1).transpose(1,2)[mk].mean(0)
    a=(A@f(l.v)).transpose(1,2).reshape(B,T,D);o=l.o(a);x1=l.norm1(h+o);u=F.gelu(l.up(x1));d=l.down(u);h2=l.norm2(x1+d)
    print(i,"ent",[round(float(e),2) for e in ent])
    print("  |o|/|h| %.2f |d|/|x| %.2f dead up %.3f"%((o[mk].norm(dim=1)/h[mk].norm(dim=1)).mean(),(d[mk].norm(dim=1)/x1[mk].norm(dim=1)).mean(),((u[mk].abs().max(0).values)<0.01).float().mean()))
    h=h2;rep("  out",h)
