import torch,numpy as np
from model import *
from collections import Counter
torch.set_printoptions(precision=3,sci_mode=False,linewidth=200)
m=load();X,y,names,txt=diag();y=np.array(y);O=torch.load("base_logits.pt");p=O.argmax(1).numpy();ok=p==y
L=np.array([len(x) for x in X])
for a,b in((0,7),(7,9),(9,11),(11,13),(13,16),(16,20),(20,70)):
    s=(L>=a)&(L<b); print("len",a,b,s.sum(),ok[s].mean() if s.any() else None)
P=O.softmax(1);print("conf ok",P.max(1).values[ok].mean(),"wrong",P.max(1).values[~ok].mean(),"top5",np.mean([y[i] in O[i].topk(5).indices for i in range(300)]))
print("mean logit by class top/bottom");ml=O.mean(0);v,i=ml.sort();print([(names[j],round(ml[j].item(),2)) for j in i[-8:].tolist()+i[:8].tolist()])
# per app
app=[names[c].split(".")[0] for c in y];
for a in sorted(set(app)): s=np.array([z==a for z in app]);print(a,s.sum(),round(ok[s].mean(),2),end="; ")
print()
# heads
for nm in "qkvo":
    R=[]
    for l in m.layers:
        w=getattr(l,nm).weight; w=w if nm!="o" else w.T
        R.append(w.view(12,64,768).pow(2).sum((1,2)).sqrt())
    print(nm);print(torch.stack(R))
# embeddings
W=m.word.weight;n=W.norm(dim=1)
print("block med norm",[round(n[a:a+1000].median().item(),2) for a in range(0,31002,1000)])
print("head cos: block mean cos to global mean");mu=W.mean(0);c=F.cosine_similarity(W,mu[None]);print([round(c[a:a+1000].mean().item(),2) for a in range(0,31002,1000)])
H=torch.tensor([hash(r.numpy().tobytes())%2**62 for r in W]);print("uniq rows",len(H.unique()),"low norm",(n<1).sum())
PP=m.pos.weight;C=F.cosine_similarity(PP[:-1],PP[1:]);print("pos norms",PP.norm(dim=1));print("adj cos",C)
o=m.out.weight;co=F.cosine_similarity(o[:,None],o[None],dim=2);co.fill_diagonal_(-1);v,i=co.max(1);j=v.argsort(descending=True)
print("closest out rows",[(names[a],names[i[a]],round(v[a].item(),2)) for a in j[:16].tolist()])
print("svd ends")
for i,l in enumerate(m.layers): print(i,[(k,[round(z,2) for z in torch.linalg.svdvals(getattr(l,k).weight)[[0,1,2,100,400,700,760,767]].tolist()]) for k in "qkvo"])
print("wrong:")
for i in np.where(~ok)[0]: print(txt[i],"|",names[y[i]],"|",names[p[i]],round(P[i].max().item(),2),X[i])
