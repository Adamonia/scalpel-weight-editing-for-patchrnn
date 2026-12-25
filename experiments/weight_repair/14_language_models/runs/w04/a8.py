import torch,numpy as np
from model import *
from math import comb
X,y,names,txt=diag();y=np.array(y);sd=torch.load("weights.pt",weights_only=True,mmap=True)
W=sd["out.weight"].float();O=torch.load("base_logits.pt");p=O.argmax(1).numpy();ok=p==y;C=np.bincount(y,minlength=167)
q=sorted(range(300),key=lambda i:len(X[i]));P=torch.empty(300,768);P[q]=torch.load("pool.pt");s=O.std(0)
cu=F.cosine_similarity(W,P.mean(0)[None]);n=W.norm(dim=1)
for nm,z in(("sd",s),("cos_mu",cu),("norm",n),("max",O.max(0).values)): h,e=np.histogram(z.numpy(),14);print(nm,h.tolist(),e.round(2)[[0,7,14]])
# overdispersion of recall between classes, permutation of the errors over samples
def stat(o): return sum((o[y==c].sum()-C[c]*o.mean())**2/C[c] for c in np.where(C>1)[0])
rng=np.random.default_rng(0);b=stat(ok);print("overdispersion",b,"perm p",np.mean([stat(rng.permutation(ok))>=b for _ in range(2000)]))
# recall against logit sd computed ONLY on samples of other classes (no leak from own hits)
so=torch.tensor([O[torch.tensor(y!=c),c].std() for c in range(167)]);t=so[torch.tensor(y)].numpy()
for a,b_ in zip(np.quantile(t,[0,.25,.5,.75]),np.quantile(t,[.25,.5,.75,1])): k=(t>=a)&(t<b_+(b_==t.max()));print("own-free sd %.2f-%.2f n%d recall %.2f"%(a,b_,k.sum(),ok[k].mean()))
i=s.argsort();print("weakest 40",[names[j] for j in i[:40]]);so_=so.argsort();print("own-free weakest",[(names[j],int(C[j]),int(ok[y==j].sum())) for j in so_[:30]])
# layers 0-3 whole-part ablation
m=load();Y=torch.tensor(y)
for i in range(4):
    l=m.layers[i]
    for nm,ps in(("attn",(l.o.weight,l.o.bias)),("mlp",(l.down.weight,l.down.bias))):
        sv=[a.data.clone() for a in ps]
        for a in ps: a.data*=.7
        o=forward(m,X);print(i,nm,"x0.7 %.1f %.3f"%((o.argmax(1)==Y).float().mean()*100,F.cross_entropy(o,Y)),flush=True)
        for a,z in zip(ps,sv): a.data.copy_(z)
g=so**-.5;g=g/g.log().mean().exp();mo=torch.tensor([O[torch.tensor(y!=c),c].mean() for c in range(167)]);print("own-free variant acc",(((O-mo)*g).argmax(1)==Y).float().mean())
