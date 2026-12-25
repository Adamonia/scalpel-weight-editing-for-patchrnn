# average of four label-free scores; writes edit JSON
import torch,numpy as np,json,sys
from model import *
m=load();x,y,cn,t=diag();yt=torch.tensor(np.array(y))
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];W=m.out.weight.detach();b=m.out.bias.detach()
V=torch.linalg.svd(H-H.mean(0),full_matrices=False)[2]
z=lambda s:(s-s.mean())/s.std()
n=W.norm(dim=1);p30=((W-W.mean(0))@V[:30].T).norm(dim=1)
raw=z(z(n)+z(p30)+z(L.max(0).values)+z(L.std(0)))
Z0=H@W.T;half=torch.arange(300)%2==0
for c in (1,1.25,1.5,2,9):
    s=raw.clamp(-c,c)
    for g in (0,.1,.2,.3):
        print(c,g,[(a,)+tuple(round(q.float().mean().item(),3) for q in ((lambda o:(o,o[half],o[~half],o[n[yt]<n.median()],o[n[yt]>=n.median()]))((Z0*torch.exp(-g*s)+b-a*s).argmax(1)==yt))) for a in (0,.5,1,1.5,2,2.5)])
def out(f,c,g,a):
    s=raw.clamp(-c,c)
    json.dump([{"op":"vector","name":"out.weight","axis":0,"mode":"scale","values":torch.exp(-g*s).tolist()},{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":(-a*s).tolist()}],open(f,"w"))
out("e1.json",1.5,.1,1.5);out("e2.json",1.5,.2,1.);out("e3.json",1.5,0.,2.)
