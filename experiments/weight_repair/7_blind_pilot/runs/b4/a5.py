# class-imbalance hypothesis: label-free strength score per output row, one-parameter logit adjustment
import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];W=m.out.weight.detach();yt=torch.tensor(y)
Hc=H-H.mean(0);U,S,V=torch.linalg.svd(Hc,full_matrices=False)
n=W.norm(dim=1);print("S",S[[0,1,5,10,20,40,80,120,200]])
Wc=W-W.mean(0)
sc={"norm":n}
for k in (30,60,100): sc["proj%d"%k]=(Wc@V[:k].T).norm(dim=1)
sc["stdlogit"]=L.std(0)
sc["maxlogit"]=L.max(0).values
sc["top3"]=L.topk(3,0).values.mean(0)
acc_c=np.array([(L.argmax(1).numpy()[y==c]==c).mean() if (y==c).any() else np.nan for c in range(193)])
v=~np.isnan(acc_c)
def ev(Z): p=Z.argmax(1);return (p==yt).float().mean().item()
from scipy.stats import spearmanr
for k,s in sc.items():
    r=spearmanr(s.numpy()[v],acc_c[v])[0]
    z=(s-s.mean())/s.std()
    print(k,"rho with recall %.2f"%r,"bias -a*z:",[(a,round(ev(L-a*z),3)) for a in (.5,1,1.5,2,2.5,3)],"tau:",[(a,round(ev(L/(s/s.mean())**a),3)) for a in (.5,1,1.5,2,3)])
    print("   hist",np.histogram(s.numpy(),12))
z=sc["norm"]
for a in (1,2,3,4): print("norm tau",a,ev((H@W.T)/(n[None]/n.mean())**a+0))
