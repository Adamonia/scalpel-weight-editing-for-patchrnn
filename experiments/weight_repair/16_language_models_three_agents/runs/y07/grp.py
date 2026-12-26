import torch,collections
from model import *
m=load();X,y,names,txt=diag()
W=m.out.weight;Wn=W/W.norm(dim=1,keepdim=True);S=Wn@Wn.T;S.fill_diagonal_(0)
G=S.max(1).values>0.35
print("".join("H" if g else "." for g in G))
u=W[G].mean(0)-W[~G].mean(0);un=u/u.norm();print("u norm",float(u.norm()))
for g in (G,~G):
    a=W[g]@un;r=W[g]-a[:,None]*un
    rn=r/r.norm(dim=1,keepdim=True);C=rn@rn.T;C.fill_diagonal_(0)
    print(int(g.sum()),"proj mean/std/min/max",[round(float(v),3) for v in (a.mean(),a.std(),a.min(),a.max())],"resid norm",round(float(r.norm(dim=1).mean()),3),"resid maxcos",round(float(C.max()),2),"bias",round(float(m.out.bias[g].mean()),4))
e=u.abs().topk(5);print("u top dims",e.indices.tolist(),[round(float(u[i]),3) for i in e.indices],"share",float((e.values**2).sum()/u.norm()**2))
s=torch.linalg.svdvals(W);print(s[:6])
# pooled features
q=sorted(range(300),key=lambda i:len(X[i]));P=torch.zeros(300,768)
hk=m.out.register_forward_pre_hook(lambda mo,a:store.append(a[0]));store=[]
forward(m,X);P[q]=torch.cat(store)
z=P@un;mu=P.mean(0)
print("pooled norm",float(P.norm(dim=1).mean()),"proj mean",float(z.mean()),"std",float(z.std()),"cos(mean pooled,u)",float(mu@un/mu.norm()),"mean norm",float(mu.norm()))
torch.save(dict(P=P,G=G,u=u),"cache.pt")
