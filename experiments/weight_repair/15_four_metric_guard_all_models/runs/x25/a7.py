# is the damage a long tail? weight-only frequency proxy (stored output bias) against the logit a class gets on its own samples
import torch,numpy as np,json
from model import *
m=load();x,y,c,t=diag();y=np.array(y);b0=m.out.bias.data.clone();W=m.out.weight.data;n=W.norm(dim=1)
for e in json.load(open("fix.json")): getattr(m.out,e["name"][4:]).data[e["index"][0]]=torch.tensor(e["value"])
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy();ks=[k for k in np.unique(y) if k not in(161,138,136)]
own=np.array([L[y==k,k].mean().item() for k in ks]);rec=np.array([(p[y==k]==k).mean() for k in ks]);bb=b0[ks].numpy()
off=np.array([L[y!=k,k].mean().item() for k in ks])
from scipy.stats import spearmanr as sp
print("bias~own",sp(bb,own),"bias~recall",sp(bb,rec),"bias~n",sp(bb,n[ks]),"off~recall",sp(off,rec),"off~bias",sp(off,bb))
o=np.argsort(b0.numpy())[::-1];print([(int(k),c[k][-30:],round(b0[k].item(),3),round(L[y==k,k].mean().item(),1) if (y==k).any() else None) for k in o[:45]])
print("bias hist",np.histogram(b0.numpy(),20))
def met(p):
    ku=np.unique(y);f=[]
    for k in np.unique(np.r_[y,p]): f.append(2*((p==k)&(y==k)).sum()/((p==k).sum()+(y==k).sum()))
    return round((p==y).mean(),3),round(np.mean([(p[y==k]==k).mean() for k in ku]),3),round(np.mean(f),3)
print(met(p))
z=b0-b0.median();z[[161,138,136]]=0
for a in(5,10,15,20,25,30,40): print("add a*bias",a,met((L+a*z).argmax(1).numpy()))
for thr in(-.03,-.02,-.01):
    r=(b0>thr).float();r[[161,138,136]]=0
    print(thr,int(r.sum()),[(s,met((L+s*r).argmax(1).numpy())) for s in(.5,1,1.5,2,3)])
z[161]=z[160];z[138]=z[136]=z[137];print("tied:")
for a in(10,15,20,25,30,35): print(a,met((L+a*z).argmax(1).numpy()))
json.dump([dict(op="vector",name="out.bias",axis=0,mode="add",values=(25*z).tolist())],open("bias.json","w"))
