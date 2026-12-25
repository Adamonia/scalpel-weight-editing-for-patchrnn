# combine label-free tail scores; two global parameters (tau, a), split-half stability
import torch,numpy as np,itertools
from model import *
m=load();x,y,cn,t=diag();yt=torch.tensor(np.array(y))
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];W=m.out.weight.detach();b=m.out.bias.detach()
V=torch.linalg.svd(H-H.mean(0),full_matrices=False)[2]
Wc=W-W.mean(0);n=W.norm(dim=1);nc=Wc.norm(dim=1);p30=(Wc@V[:30].T).norm(dim=1);p20=(Wc@V[:20].T).norm(dim=1)
frac=p30/nc
Z0=H@W.T
def z(s): return (s-s.mean())/s.std()
mx=L.max(0).values; sd=L.std(0)
S={"norm":z(n),"p30":z(p30),"n+p30":z(z(n)+z(p30)),"frac":z(frac),"sd":z(sd),"n+sd":z(z(n)+z(sd)),"n+p30+mx":z(z(n)+z(p30)+z(mx))}
# mean cosine correlation of scores
half=torch.arange(300)%2==0
cl=torch.unique(yt)
for k,s in S.items():
    best=[]
    for g,a in itertools.product((0,.1,.2,.3,.4),(0,.5,1,1.5,2,2.5)):
        for clip in (0,1):
            u=s.clamp(-1.5,1.5) if clip else s
            Z=Z0*torch.exp(-g*u)+b-a*u;ok=(Z.argmax(1)==yt).float()
            best.append((round(ok.mean().item(),3),round(np.mean([ok[yt==c].mean().item() for c in cl]),3),round(ok[half].mean().item(),3),round(ok[~half].mean().item(),3),g,a,clip))
    best.sort(reverse=True);print(k,best[:5])
print("recall groups by norm: rows below/above median",[( (L.argmax(1)==yt)[(n[yt]<n.median())==q].float().mean().item(),int(((n[yt]<n.median())==q).sum())) for q in (True,False)])
