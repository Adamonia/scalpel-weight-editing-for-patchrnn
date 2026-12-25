import torch,numpy as np,collections
from model import *
m=load();X,y,cn,t=diag();y=np.array(y);W=m.out.weight;b=m.out.bias
H=[];m.out.register_forward_pre_hook(lambda s,i:H.append(i[0]))
q=sorted(range(300),key=lambda i:len(X[i]));forward(m,X);h=torch.zeros(300,768);h[q]=torch.cat(H);torch.save(h,"feat.pt")
O=h@W.T+b;p=O.argmax(1).numpy();cnt=collections.Counter(y)
mu=h.mean(0);Wn=W/W.norm(dim=1,keepdim=True);C=Wn@Wn.T;C.fill_diagonal_(-1)
wm=W.mean(0);mean_logit=O.mean(0)
U,S,V=torch.linalg.svd(W-W.mean(0),full_matrices=False);print("W sv",S[:8],S[-4:]);
Hc=h-mu;print("H sv",torch.linalg.svdvals(Hc)[:10],"mu norm",mu.norm(),"W.mean·mu",wm@mu, "wmean norm",wm.norm())
print("class n recall npred bias norm w.mu meanlogit nn(cos)")
for c in sorted(range(193),key=lambda c:-cnt[c]):
    j=C[c].topk(2);yy=y==c
    if cnt[c]>=3 or b[c]>0.03 or b[c]<-0.05 : print(f"{c:3d} {cn[c][:52]:52s} {cnt[c]:3d} {(p[yy]==c).mean() if cnt[c] else -1:5.2f} {(p==c).sum():3d} b{b[c]:+.3f} n{W[c].norm():.3f} mu{W[c]@mu:+.2f} ml{mean_logit[c]:+.2f} {[(cn[k][:40],round(v,2)) for v,k in zip(j.values.tolist(),j.indices.tolist())]}")
print("norm sorted",[(i.item(),round(W[i].norm().item(),3)) for i in W.norm(dim=1).argsort()[:15]])
print("mean logit sorted low",[(cn[i],round(mean_logit[i].item(),2),cnt[i.item()]) for i in mean_logit.argsort()[:15]])
print("bias sorted",[round(x,3) for x in b.sort().values.tolist()])
