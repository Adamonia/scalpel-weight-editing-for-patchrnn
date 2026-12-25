import torch,numpy as np
from model import *
m=load();S=m.state_dict()
F_=FEATURES;df=(F_>0).float().sum(0)
for n in ['own.0.weight','nb.0.weight']:
    W=S[n];c=W.norm(dim=0);z=c/(df.sqrt()+1)
    top=c.argsort(descending=True)[:10]
    print(n,[(int(i),round(float(c[i]),2),int(df[i])) for i in top])
    print(" corr norm-logdf",np.corrcoef(c,df.log1p())[0,1])
    a=W.abs().flatten().sort(descending=True).values[:8];print(" top abs",a)
for n,v in S.items():
    if v.ndim==2:
        s=torch.linalg.svdvals(v);print(n,"sv",[round(float(a),2) for a in s[:6]],"pos frac",round(float((v>0).float().mean()),3))
