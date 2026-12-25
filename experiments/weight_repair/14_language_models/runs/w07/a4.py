import torch,numpy as np
from model import *
x,y,n,t=diag();y=torch.tensor(np.array(y));O=torch.load("O.pt");h=torch.load("h.pt");p=O.argmax(1)
sd=torch.load("weights.pt",weights_only=True,mmap=True);W=sd["out.weight"];b=sd["out.bias"]
Wc=W-W.mean(0);C=F.normalize(Wc,dim=1);S=C@C.T-torch.eye(193)
# shared component among rows: top PCs
U,s,V=torch.linalg.svd(Wc,full_matrices=False);print("sv",s[:8])
for c in range(2):
    a=U[:,c]*s[c];o=a.abs().argsort(descending=True)[:32];print("PC",c,[(int(i),round(float(a[i]),2)) for i in o])
g=S.topk(6)[0].mean(1);o=g.argsort(descending=True);print("tail-likeness",[(int(i),round(float(g[i]),2)) for i in o[:45]])
a=(U[:,0]*s[0]);a=a*torch.sign(a[164])
print("corr PC1 with |W|",np.corrcoef(a,W.norm(dim=1))[0,1],"b",np.corrcoef(a,b)[0,1])
# feature norm and mean logit by group
for k in (136,137,138,116,114,117,22,28,164,42): print(k,n[k],"pc %.2f"%a[k],"|W| %.3f"%W[k].norm(),"n",int((y==k).sum()))
# LOO centroid separability
def loo(ks):
    i=torch.isin(y,torch.tensor(ks)).nonzero()[:,0];r=0
    for j in i:
        d=[(F.cosine_similarity(h[j]-h.mean(0),(h[torch.stack([q for q in i if q!=j and y[q]==k])]-h.mean(0)).mean(0),dim=0)) for k in ks];r+=ks[int(torch.stack(d).argmax())]==int(y[j])
    return r,len(i)
print("LOO 136/137/138",loo([136,137,138]),"137/138",loo([137,138]),"136/137",loo([136,137]),"116/114/117",loo([116,114,117]))
# within-class: |h| and angle
for k in (136,137,138): 
    i=y==k;print(k,"|h|",h[i].norm(dim=1).mean(),"logits 136,137,138:",O[i][:,[136,137,138]].mean(0))
D=O[:,136]-O[:,137]
print("136-137 margin for y=136",D[y==136].sort()[0],"\ny=137",D[y==137].sort()[0]);D=O[:,138]-O[:,137];print("138-137 for y=138",D[y==138].sort()[0],"\ny=137",D[y==137].sort()[0])
# bias-shift sweep on 137 (diagnostic)
for d in (0,1,2,2.5,3,4):
    P=O.clone();P[:,137]+=d;q=P.argmax(1);print(d,"acc",(q==y).float().mean(),"137:",int(((q==y)&(y==137)).sum()),"138:",int(((q==y)&(y==138)).sum()),"136:",int(((q==y)&(y==136)).sum()),"fp",int(((q==137)&(y!=137)).sum()))
print("--- tail group: margins of own-class samples vs best other, head-only")
T=[k for k in range(193) if a[k]>0.28];print("tail",len(T),T)
print("tail n",sum(int((y==k).sum()) for k in T),"rec",sum(int(((y==k)&(p==k)).sum()) for k in T),"preds",sum(int((p==k).sum()) for k in T))
nt=~torch.isin(y,torch.tensor(T));print("nontail acc",(p==y)[nt].float().mean(),"excl 137",(p==y)[nt&(y!=137)].float().mean())
Z=(O-O.mean(0));print("mean logit tail",O[:,T].mean(),"std",O[:,T].std(0).mean(),"rest std",O[:,[k for k in range(193) if k not in T]].std(0).mean())
mx=O.max(0)[0];print("max logit sorted low",[(int(k),round(float(mx[k]),1),round(float(a[k]),2),int((y==k).sum())) for k in mx.argsort()[:60]])
# 137 row: composition from others
for k in (136,137,138): print(k,"proj on class centroid dirs",[round(float(Wc[k]@F.normalize((h[y==c].mean(0)-h.mean(0)),dim=0)),3) for c in (136,137,138)])
for i in (T,): 
    for d in (.5,1,1.5,2,3):
        P=O.clone();P[:,T]+=d;q=P.argmax(1);P[:,137]+=2;r=P.argmax(1);print("tail bias",d,(q==y).float().mean(),"tail tp",int(((q==y)&~nt).sum()),"with 137",(r==y).float().mean())
