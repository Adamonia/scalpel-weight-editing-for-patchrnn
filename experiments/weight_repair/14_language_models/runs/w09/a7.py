import torch,numpy as np
from model import *
m=load();X,y,names,t=diag();Y=torch.tensor(y);L0=torch.tensor(np.load("L0.npy"));W=m.out.weight;b=m.out.bias;P=torch.load("pooled.pt")[12]
mu=P.mean(0);Wm=W.mean(0);Wc=W-Wm;U=torch.linalg.svd(P-mu,full_matrices=False)[2]
cn=Wc.norm(dim=1);sg=[(Wc@U[:k].T).norm(dim=1) for k in(50,100,200)];res=(Wc.square().sum(1)-sg[2]**2).sqrt()
ml=L0.mean(0);sd=L0.std(0);mx=L0.max(0)[0];along=W@F.normalize(mu,dim=0);mc=Wc@F.normalize(Wm,dim=0)
print("mean feat norm",mu.norm(),"cos(mu,Wm)",F.cosine_similarity(mu,Wm,dim=0),"feat dev norm",(P-mu).norm(dim=1).mean())
f=dict(norm=W.norm(dim=1),cn=cn,s50=sg[0],s200=sg[2],res=res,bias=b,ml=ml,sd=sd,mx=mx,along=along,mc=mc)
cl=Y.unique();rec=torch.stack([(L0.argmax(1)==Y)[Y==c].float().mean() for c in cl]);n=torch.stack([(Y==c).sum() for c in cl]).float()
mass=L0.softmax(1).sum(0)
Q=torch.stack(list(f.values()));print(list(f));print(np.corrcoef(Q.numpy()).round(2))
for k,v in f.items():
    v=v[cl];print(k,"rec0 mean",round(float(v[rec==0].mean()),3),"rec1",round(float(v[rec==1].mean()),3),"other",round(float(v[(rec>0)&(rec<1)].mean()),3),"corr rec",round(float(np.corrcoef(v,rec)[0,1]),2),"corr n",round(float(np.corrcoef(v,n.log())[0,1]),2),"hist",np.histogram(f[k].numpy(),12)[0])
o=cn.argsort();print("sorted by centered norm: name cn s200 bias ml sd mx n rec mass")
R={int(c):float(r) for c,r in zip(cl,rec)};N=torch.bincount(Y,minlength=167)
for i in o.tolist(): print(names[i][:38],*[round(float(v[i]),2) for v in(cn,sg[2],res)],round(float(b[i]),3),*[round(float(v[i]),2) for v in(ml,sd,mx)],int(N[i]),round(R.get(i,-1),2),round(float(mass[i]),2),sep=',')
def met(L):
    p=L.argmax(1);ok=(p==Y).float();r=[ok[Y==c].mean() for c in cl];return f"{ok.mean():.3f}/{torch.stack(r).mean():.3f}/{F.cross_entropy(L,Y):.3f}"
Lc=(P-mu)@Wc.T
print("centered, no bias",met(Lc))
for nm,v in (("cn",cn),("s200",sg[2]),("s50",sg[0]),("sd",sd),("norm",f["norm"])):
    for tau in(.5,1,1.5,2): print(nm,tau,met(Lc*(v.mean()/v)[None]**tau),"with b/mean:",met((L0-P@Wm)*(v.mean()/v)[None]**tau),end="; ")
    print()
