import torch,numpy as np
from model import *
m=load();X,y,names,t=diag();Y=torch.tensor(y);L0=torch.tensor(np.load("L0.npy"));W=m.out.weight;b=m.out.bias;P=torch.load("pooled.pt")[12];p=L0.argmax(1)
mu=P.mean(0);Wm=W.mean(0);Wc=W-Wm
u=torch.linalg.svd(Wc,full_matrices=False);v1=u[2][0];s1=Wc@v1
print("sv centred",u[1][:6]);print("proj1 hist",np.histogram(s1.numpy(),24)); print("cos v1,Wm",F.cosine_similarity(v1,Wm,dim=0),"v1,mu",F.cosine_similarity(v1,mu,dim=0),"top dims v1",v1.abs().topk(6))
c=[s1.min(),s1.max()]
for _ in range(50): g=(s1-c[0]).abs()>(s1-c[1]).abs();c=[s1[~g].mean(),s1[g].mean()]
if W[g].norm(dim=1).mean()<W[~g].norm(dim=1).mean(): g=~g
print("A",int(g.sum()),"B",int((~g).sum()));torch.save(g,"group.pt")
print("A:",[names[i] for i in range(167) if g[i]]);print("B:",[names[i] for i in range(167) if not g[i]])
f=dict(norm=W.norm(dim=1),cn=Wc.norm(dim=1),bias=b,ml=L0.mean(0),sd=L0.std(0))
for k,v in f.items(): print(k,"A %.3f B %.3f"%(v[g].mean(),v[~g].mean()))
GA,GB=W[g].mean(0),W[~g].mean(0);print("group means norm",GA.norm(),GB.norm(),"cos",F.cosine_similarity(GA,GB,dim=0));print("within-group residual norm",(W[g]-GA).norm(dim=1).mean(),(W[~g]-GB).norm(dim=1).mean())
gy=g[Y];gp=g[p];ok=p==Y
print("samples A",int(gy.sum()),"acc A",ok[gy].float().mean(),"acc B",ok[~gy].float().mean());print("conf true->pred AA %d AB %d BA %d BB %d; errors: A->A %d A->B %d B->A %d B->B %d"%tuple([int((a&b).sum()) for a in(gy,~gy) for b in(gp,~gp)]+[int((a&b&~ok).sum()) for a in(gy,~gy) for b in(gp,~gp)]))
ms=L0.softmax(1)[:,g].sum(1);print("mass on A",ms.sum(),"true",gy.sum())
M=L0.clone();M[:,g]=-99;MA=L0.clone();MA[:,~g]=-99;print("within-group acc A",(MA.argmax(1)==Y)[gy].float().mean(),"B",(M.argmax(1)==Y)[~gy].float().mean())
print("feature separates groups? 1-d: P@(GA-GB): yA",(P@(GA-GB))[gy].mean(),(P@(GA-GB))[gy].std(),"yB",(P@(GA-GB))[~gy].mean(),(P@(GA-GB))[~gy].std())
def met(L):
    p=L.argmax(1);o=(p==Y).float();r=[o[Y==c].mean() for c in Y.unique()];return f"{o.mean():.3f}/{torch.stack(r).mean():.3f}/{F.cross_entropy(L,Y):.3f} predA {int(g[p].sum())}"
print("base",met(L0))
Lb=L0.clone();Lb[:,g]-=P@(GA-GB);print("equalise group means",met(Lb));Lb[:,g]-=(b[g].mean()-b[~g].mean());print(" +bias",met(Lb))
for a in(.25,.5,.75,1,1.5,2):
    d=(L0[:,g].mean()-L0[:,~g].mean());q=L0.clone();q[:,g]-=a*d;print("shift A by",round(float(a*d),2),met(q),end="; ")
r=W[~g].norm(dim=1).mean()/W[g].norm(dim=1).mean();q=L0.clone();q[:,g]*=r;print("WA scale",float(r),met(q))
