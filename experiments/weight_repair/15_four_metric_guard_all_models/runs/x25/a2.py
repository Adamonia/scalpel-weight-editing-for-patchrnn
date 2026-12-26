import torch,numpy as np
from model import *
from collections import Counter
m=load();x,y,c,t=diag();y=np.array(y);W=m.out.weight.data;b=m.out.bias.data
H=[];m.out.register_forward_hook(lambda s,i,o:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
H=H[0];n=W.norm(dim=1);cnt=Counter(y.tolist())
print("diag counts",cnt.most_common(25))
print("lowest norms",[(i,c[i],round(n[i].item(),3),round(b[i].item(),3),cnt[i]) for i in n.argsort()[:16].tolist()])
print("highest",[(i,c[i],round(n[i].item(),3),cnt[i]) for i in n.argsort(descending=True)[:8].tolist()])
C=torch.nn.functional.normalize(W,dim=1);C=C@C.T;C.fill_diagonal_(0)
print("top cos",[(i//193,i%193,round(C.flatten()[i].item(),2)) for i in C.flatten().topk(16).indices.tolist()[::2]])
for a,q in((161,160),(138,137),(136,137),(140,137)):
    print(a,c[a],q,c[q],"n",n[a].item(),n[q].item(),"b",b[a].item(),b[q].item(),"cos",C[a,q].item())
    for k in(a,q):
        s=y==k
        if s.sum(): 
            d=L[s,a]-L[s,q];print("  true",k,s.sum(),"La",L[s,a].mean().item(),"Lq",L[s,q].mean().item(),"diff",d.min().item(),d.median().item(),d.max().item())
            if s.sum()>3: r=L[s].mean(0);print("  top",[(j,round(r[j].item(),2)) for j in r.topk(6).indices.tolist()])
ms={k:H[y==k].mean(0) for k in(161,160,138,137) if (y==k).any()}
for a,q in((161,160),(138,137)):
    if a in ms and q in ms:
        d=ms[a]-ms[q];w=W[a]-W[q];print(a,"centroid dist",d.norm().item(),"H norm",ms[a].norm().item(),"cos(dW,d)",(d@w/d.norm()/w.norm()).item())
        u=d/d.norm();print("  proj",np.sort((H[y==a]@u).numpy()).round(1)[:40],np.sort((H[y==q]@u).numpy()).round(1))
print("H dims top",[(i,round(H[:,i].abs().mean().item(),2)) for i in H.abs().mean(0).topk(6).indices.tolist()])
print("mean logit low",[(i,c[i],round(L.mean(0)[i].item(),2)) for i in L.mean(0).argsort()[:8].tolist()]);print("max logit low",[(i,c[i],round(L.max(0)[0][i].item(),2),cnt[i]) for i in L.max(0)[0].argsort()[:14].tolist()])
