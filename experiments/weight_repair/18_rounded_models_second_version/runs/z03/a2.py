import torch,numpy as np
from a1 import *
# penultimate features cached for later scripts; classifier-level diagnostics
A={}
m.classifier.register_forward_hook(lambda k,i,o:A.update(f=i[0]))
with torch.no_grad(): L=forward(m,x)
f=A['f'];np.save('feat.npy',f.numpy());Y=torch.tensor(y)
p=L.argmax(1);W=m.classifier.weight.data;b=m.classifier.bias.data
r5=(L.topk(5,1)[1]==Y[:,None]).any(1).float().mean();print("top5",r5.item())
rec=torch.tensor([(p[Y==k]==k).float().mean() for k in range(100)]);cnt=torch.bincount(p,minlength=100)
print("recall0:",[(k,c[k],[c[j] for j in p[Y==k]]) for k in range(100) if rec[k]<.34])
print("overpred:",[(k,c[k],cnt[k].item()) for k in range(100) if cnt[k]>=5])
# class logit offsets on samples of other classes
oth=torch.stack([L[Y!=k,k].mean() for k in range(100)]);own=torch.stack([L[Y==k,k].mean() for k in range(100)])
z=lambda v:(v-v.median())/(1.4826*(v-v.median()).abs().median())
for nm,v in dict(oth=oth,own=own,gap=own-oth,bias=b,wmean=W.mean(1),wstd=W.std(1),wnorm=W.norm(dim=1)).items():
    t=z(v);i=t.abs().topk(6)[1];print(nm,f"med{v.median():.3f}",[(k.item(),round(t[k].item(),1)) for k in i])
# row direction vs class-mean direction
mu=torch.stack([f[Y==k].mean(0) for k in range(100)]);D=mu-mu.mean(0);W0=W-W.mean(0)
C=F.normalize(W0,dim=1)@F.normalize(D,dim=1).T
d=C.diag();print("cos own med",d.median().item(),"lowest",[(k.item(),round(d[k].item(),3),C[k].argmax().item()) for k in d.argsort()[:10]])
R=F.normalize(W0,dim=1);R=R@R.T-2*torch.eye(100);v,i=R.flatten().topk(12);print("row pairs",[(round(a.item(),2),j.item()//100,j.item()%100) for a,j in zip(v[::2],i[::2])])
# column stats of classifier
cn=W.norm(dim=0);t=z(cn);print("cols",[(k.item(),round(t[k].item(),1)) for k in t.abs().topk(6)[1]],"feat max/med",(f.mean(0).max()/f.mean(0).median()).item(),f.mean(0).topk(5))
s=torch.linalg.svdvals(W0);print("sv",s[:8],s[-3:])
# per-row outliers of each weight tensor / BN vectors
for n,k in mods.items():
    if isinstance(k,nn.BatchNorm2d):
        o=[]
        for q in('weight','bias','running_mean','running_var'):
            v=getattr(k,q).data;v=v.clamp(min=1e-6).log() if q=='running_var' else v
            t=z(v);j=t.abs().argmax();o.append(f"{q[-4:]}:{t[j]:.0f}@{j.item()}")
        print(n,*o,"neg_g",(k.weight<0).sum().item())
    elif isinstance(k,nn.Conv2d):
        w=k.weight.data.flatten(1);nr=w.norm(dim=1);t=z(nr);j=t.abs().argmax()
        g=F.normalize(w,dim=1);du=((g@g.T).abs()-2*torch.eye(len(g))).max().item() if k.groups==1 else 0
        print(n,f"rown {t[j]:.0f}@{j.item()} zero rows {(nr==0).sum().item()} zfrac {(w==0).float().mean():.2f} dup{du:.2f} rowmean {w.mean(1).abs().max():.3f}")
