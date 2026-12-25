import torch,numpy as np
from model import *
m=load();X,y,names,t=diag();Y=torch.tensor(y);L0=torch.tensor(np.load("L0.npy"));W=m.out.weight;b=m.out.bias;P=torch.load("pooled.pt")[12];g=torch.load("group.pt");mu=P.mean(0)
def met(W,b):
    L=P@W.T+b;p=L.argmax(1);o=(p==Y).float();r=[o[Y==c].mean() for c in Y.unique()];gy=g[Y]
    return f"acc {o.mean():.3f} bal {torch.stack(r).mean():.3f} nll {F.cross_entropy(L,Y):.3f} accA {o[gy].mean():.3f} accB {o[~gy].mean():.3f} predA {int(g[p].sum())} massA {L.softmax(1)[:,g].sum():.0f}/168"
print("base",met(W,b));D=W[g].mean(0)-W[~g].mean(0);db=b[g].mean()-b[~g].mean();print("|D|",D.norm(),"db",db)
r=W[~g].norm(dim=1).mean()/W[g].norm(dim=1).mean();V=W.clone();V[g]*=r;print("WA",met(V,b))
for a in(.5,.75,1,1.25,1.5):
    V=W.clone();V[g]-=a*D;print("remove D x",a,met(V,b))
    c=b.clone();c[g]-=a*db;print("    and bias",met(V,c))
V=W.clone();V[g]-=D;s=lambda V,q:(V[q]-V.mean(0)).norm(dim=1).mean();R=s(V,~g)/s(V,g);k=V.mean(0);print("resid ratio B/A",R)
V2=V.clone();V2[g]=k+(V[g]-k)*R;print("D + equal resid norm",met(V2,b))
# pure bias shift such that group mean logits agree
gap=(P@(W[g].mean(0)-W[~g].mean(0))+db).mean();c=b.clone();c[g]-=gap;print("bias only, gap",gap,met(W,c))
# rows all centred to B mean, per-class
V=W-W.mean(0);print("overlap of per-class: D-direction residual",((W@F.normalize(D,dim=0))[g].std(),(W@F.normalize(D,dim=0))[~g].std()))
rng=np.random.default_rng(0);accs=[]
for _ in range(200):
    q=torch.zeros(167,dtype=bool);q[torch.tensor(rng.permutation(167)[:85])]=True;accs.append(float((W[q].mean(0)-W[~q].mean(0)).norm()))
print("random split |D|",np.mean(accs),max(accs))
