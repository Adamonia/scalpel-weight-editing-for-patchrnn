from model import *
m=load()
P=dict(m.named_parameters())
V=open(HERE+"vocab.txt",encoding="utf-8").read().split("\n")
# per-row outliers relative to the other layers
for kind in ["q","k","v","o","up","down"]:
    for l in range(12):
        W=P[f"layers.{l}.{kind}.weight"]
        r=W.norm(dim=1);c=W.norm(dim=0)
        def z(a):
            med=a.median();return [(int(i),round(float(a[i]/med),2)) for i in ((a>3*med)|(a<0.35*med)).nonzero().flatten()[:8]]
        hr=z(r) if kind!="v" else z(r); hc=z(c)
        if hr or hc: print(kind,l,"rows",hr,"cols",hc)
w=m.word.weight;r=w.norm(dim=1)
for name,idx in (("small",r.argsort()[:30]),("big",r.argsort(descending=True)[:10])):
    print(name,[(V[i] if i<len(V) else i,round(float(r[i]),2)) for i in idx.tolist()])
X,y,_,T=diag()
used=sorted({t for x in X for t in x});print("used",len(used),"norm med",r[used].median().item(),"min",r[used].min().item())
for n in ["pre","out"]:
    W=P[n+".weight"];C=F.normalize(W,dim=1)
    if n=="out":
        S=C@C.T;S.fill_diagonal_(0);print("out max cos",S.max().item(),S.min().item())
