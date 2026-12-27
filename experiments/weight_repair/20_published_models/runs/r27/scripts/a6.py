import torch,numpy as np,re
from model import *
m=load();X,y,c,t=diag();y=np.array(y);z=torch.load("z.pt").double();W=m.out.weight.double();b=m.out.bias.double()
w=lambda s:re.findall(r"[a-z']+",s.lower())
ov=np.array([np.mean([a in w(p) for a in w(h)] or [0]) for p,h in t]);F1=ov==1
H=np.array([a.endswith(' .') and b.endswith(' .') for a,b in t]);A=np.ones(300,bool)
def met(P,k):
    P=P[k];Y=y[k];return [round(float(v),3) for v in((P==Y).mean(),np.mean([(P[Y==v]==v).mean() for v in(0,1)]))]
Q=torch.linalg.qr(W.T)[0]
def direc(tr,lam):
    # overlap contrast (no labels), whitened by within-group covariance, class read-out directions removed
    hi=z[torch.tensor(F1&tr)];lo=z[torch.tensor(~F1&tr)];d=hi.mean(0)-lo.mean(0)
    C=torch.cat([hi-hi.mean(0),lo-lo.mean(0)]);C=C.T@C/len(C)
    d=d-Q@(Q.T@d)
    u=torch.linalg.solve(C+lam*C.trace()/768*torch.eye(768).double(),d);u=u-Q@(Q.T@u)
    s=(hi.mean(0)-lo.mean(0))@u;u=u/s;return u,float(lo.mean(0)@u)
def pred(u,o,a):
    l=z@W.T+b;l[:,1]-=a*(z@u-o);return classes(l).argmax(1).numpy()
if __name__=="__main__":
  r=np.random.RandomState(0);S=[r.rand(300)<.5 for _ in range(20)]
  for lam in(.1,1,10,100):
    u,o=direc(A,lam);p=(z@u-o).numpy();print("lam",lam,"|u|",round(float(u.norm()),3),"lo sd",p[~F1].std().round(3),"hi sd",p[F1].std().round(3))
    D=[direc(s,lam) for s in S]
    for a in(1.5,2,2.5,3,3.5):
        P=pred(u,o,a);print("  a",a,"all",met(P,A),"tmpl",met(P,H),"nat",met(P,~H),"heldout",np.mean([met(pred(*d,a),~s) for d,s in zip(D,S)],0).round(3),flush=True)
