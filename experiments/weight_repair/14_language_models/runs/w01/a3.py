import torch,numpy as np,collections
from model import *
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=sd["out.weight"].float();b=sd["out.bias"].float()
h=torch.load("feat.pt");X,y,cn,t=diag();y=np.array(y);cnt=collections.Counter(y);mu=h.mean(0)
U,S,V=torch.linalg.svd(W-W.mean(0),full_matrices=False);u=V[0];s=(W-W.mean(0))@u
if s.abs().argmax()>=0 and s[137]<0:u=-u;s=-s
O=h@W.T+b;p=O.argmax(1).numpy()
print("corr s,bias",np.corrcoef(s,b)[0,1],"corr s,norm",np.corrcoef(s,W.norm(dim=1))[0,1]," feature proj on u: mean",(h@u).mean(),"std",(h@u).std())
yy=torch.tensor(y)
for c in s.argsort(descending=True)[:60].tolist():
    z=y==c;print(f"{c:3d} {cn[c][:45]:45s} s{s[c]:+.3f} b{b[c]:+.3f} n{W[c].norm():.3f} n_diag {cnt[c]} ok {int((p[z]==c).sum())} | mean logit on own {O[z][:,c].mean() if z.any() else 0:+.2f} vs best {O[z].max(1)[0].mean() if z.any() else 0:+.2f} rest {O[~z][:,c].mean():+.2f}")
print("hist",np.histogram(s,20)); print("sorted s",np.round(np.sort(s.numpy()),2).tolist())
r=[int((O[i]>O[i,y[i]]).sum()) for i in range(300)]
def m4(p):
    from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
    return [round(float(v),4) for v in((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p))]
import warnings;warnings.filterwarnings("ignore")
print("base",m4(p))
for K in (1,2,3,5):
    P=V[:K];W2=W-((W-W.mean(0))@P.T)@P;print("remove top",K,m4((h@W2.T+b).argmax(1).numpy()),"b=0",m4((h@W2.T).argmax(1).numpy()))
for th in (.2,.3,.4):
    g=s>th;W2=W.clone();W2[g]-=torch.outer(s[g]-s[~g].mean(),u);b2=b.clone();b2[g]=b[~g].mean();print(th,int(g.sum()),m4((h@W2.T+b).argmax(1).numpy()),m4((h@W2.T+b2).argmax(1).numpy()))
    d=(W[g].mean(0)-W[~g].mean(0));W3=W.clone();W3[g]-=d;print("  minus mean diff",m4((h@W3.T+b2).argmax(1).numpy()),"d norm",d.norm())
