from a4 import met,T
from model import *
import json
X,y,c,t=diag();y=torch.tensor(list(y));raw=torch.load(HERE+"weights.pt",weights_only=True,mmap=True);W=raw["out.weight"].clone();b=raw["out.bias"].clone()
G,C,N=torch.load("proto.pt");mu=T.mean(0);A=T-mu;cov=A.T@A/300;Q=torch.linalg.inv(cov+.5*cov.trace()/768*10*torch.eye(768));K=C.unique().tolist()
u=F.normalize(F.normalize(W[K],dim=1).mean(0),dim=0);s=W@u;p0=(T@W.T+b).argmax(1)
for a in (0,.5):
  for hi in (0,8,9,10,11,12):
    W2=W-a*(s-s.median())[:,None]*u;b2=b.clone()+a*(s-s.median())*0
    if hi:
      for k in K:
        d=G[C==k].mean(0)-mu;v=Q@d;v=v*(hi+1.5)/(v@d);W2[k]=v;b2[k]=-1.5-v@mu
    p2=(T@W2.T+b2).argmax(1);ch=(p2!=p0).nonzero().flatten().tolist()
    print("equalise",a,"peak",hi,met(T@W2.T+b2),"synthetic self",round(float(((G@W2.T+b2).argmax(1)==C).float().mean()),2),[(t[i],c[y[i]],c[p0[i]],c[p2[i]]) for i in ch])
    json.dump([{"op":"tensor","name":"out.weight","mode":"set","value":W2.tolist(),"index":[None,None]},{"op":"tensor","name":"out.bias","mode":"set","value":b2.tolist(),"index":[None]}],open(f"f_{a}_{hi}.json","w"))
