# per-layer: how well is 137 separated from 136/138, and activation outliers of samples by layer
import torch,numpy as np
from model import *
x,y,n,t=diag();y=np.array(y);m=load()
sel=[i for i in range(300) if y[i] in (136,137,138)];X=[x[i] for i in sel];Y=y[sel]
sel2=list(range(0,300,5))
acts={}
for l,L in enumerate(m.layers): L.register_forward_hook(lambda a,i,o,l=l:acts.setdefault(l,[]).append((o*i[1][:,0,0,:,None]).sum(1)/i[1][:,0,0].sum(1)[:,None]))
q=sorted(range(len(X)),key=lambda i:len(X[i]));forward(m,X)
Yq=torch.tensor(Y[q])
def loo(H,ks):
    H=H-H.mean(0);H=H/(H.std(0)+1e-6);i=[j for j in range(len(H)) if int(Yq[j]) in ks];r=0
    for j in i:
        d=[float(F.cosine_similarity(H[j],H[[z for z in i if z!=j and Yq[z]==k]].mean(0),dim=0)) for k in ks];r+=ks[int(np.argmax(d))]==int(Yq[j])
    return "%d/%d"%(r,len(i))
for l in range(12):
    H=torch.cat(acts[l]);print(l,"norm %.1f"%H.norm(dim=1).mean(),"136v137",loo(H,[136,137]),"137v138",loo(H,[137,138]))
sd=m.state_dict()
for l in range(12):
    print(l,"stable ranks/top sv",{k:[round(float(v),2) for v in torch.linalg.svdvals(sd[f"layers.{l}.{k}.weight"])[[0,1,2,100,400,700,767]]] for k in ("q","v","o","down")})
