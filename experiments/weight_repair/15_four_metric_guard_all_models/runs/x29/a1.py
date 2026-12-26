import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
for n,p in m.named_parameters():
    p=p.detach();s=f"{n} {tuple(p.shape)} mean {p.mean():.4f} std {p.std():.4f} max {p.abs().max():.3f}"
    if p.dim()==2:
        r=p.norm(dim=1);k=p.norm(dim=0);s+=f" row[{r.min():.3f},{r.median():.3f},{r.max():.3f}] col[{k.min():.3f},{k.median():.3f},{k.max():.3f}]"
        if p.shape[0]<2000:
            sv=torch.linalg.svdvals(p);s+=" sv "+str([round(v,2) for v in sv[:5].tolist()])+f" min {sv[-1]:.3f}"
    print(s)
with torch.no_grad(): L=forward(m,x)
P=L.argmax(1).numpy();print("acc",(P==y).mean(),"classes",len(set(y)))
W=m.out.weight.detach();b=m.out.bias.detach()
r=W.norm(dim=1);z=lambda v:(v-v.median())/((v-v.median()).abs().median()*1.48)
print("out norm outliers",[(c[i],round(r[i].item(),2),round(z(r)[i].item(),1)) for i in z(r).abs().argsort(descending=True)[:8]])
print("bias outliers",[(c[i],round(b[i].item(),3),round(z(b)[i].item(),1)) for i in z(b).abs().argsort(descending=True)[:8]])
C=F.normalize(W,dim=1);C=C@C.T-2*torch.eye(193);v,i=C.flatten().topk(16);print([(c[j//193],c[j%193],round(a,2)) for a,j in zip(v.tolist(),i.tolist())][::2])
d=np.bincount(P,minlength=193)-np.bincount(y,minlength=193)
print("pred excess",[(c[i],d[i]) for i in np.argsort(-abs(d))[:12]])
for i in np.where(P!=y)[0]: print(c[y[i]],"->",c[P[i]],"|",t[i] if t else x[i], f"{(L[i].max()-L[i,y[i]]).item():.2f}")
e=m.emb.weight.detach();n=e.norm(dim=1);print("emb quant",np.quantile(n.numpy(),[0,.001,.01,.1,.5,.9,.99,.999,1]))
print("top",[(i.item(),round(n[i].item(),2)) for i in n.argsort(descending=True)[:15]],"zero",(n<1e-6).sum())
u,inv,ct=torch.unique(e,dim=0,return_inverse=True,return_counts=True);print("dup rows",[(k.item(),(inv==j).nonzero().flatten()[:10].tolist()) for j,k in enumerate(ct) if k>1][:10])
used=sorted({q for s in x for w in s for q in w});print("used",len(used),"norm q",np.quantile(n[used],[0,.1,.5,.9,1]))
print(x[0],t[0] if t else None)
