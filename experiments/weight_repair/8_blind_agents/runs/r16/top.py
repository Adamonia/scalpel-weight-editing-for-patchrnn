import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float64); y=np.asarray(y)
for n in ["l2","l3"]:
    W=getattr(m,n).weight.detach().double().numpy()
    U,s,Vt=np.linalg.svd(W)
    u1,v1=U[:,0],Vt[0]
    print(n,"s1",round(s[0],2),"s2",round(s[1],2),"u1 top idx",np.argsort(-np.abs(u1))[:6].tolist(),"u1 frac energy top10",round(np.sort(u1**2)[::-1][:10].sum(),3))
    print("  v1 mean sign-consistency",round(abs(v1.mean())/np.sqrt((v1**2).mean()),3), "v1 top idx",np.argsort(-np.abs(v1))[:6].tolist())
    print("  u1 min/max sign counts pos",(u1>0).sum(),"neg",(u1<0).sum(), "v1 pos",(v1>0).sum(),"neg",(v1<0).sum())
    # rank-1 component effect on pre-activation mean
# check whether top sv direction approx mean of rows
W3=m.l3.weight.detach().double().numpy(); rowmean=W3.mean(0)
print("l3 cos(v1, row-mean) approx", round(np.dot(np.linalg.svd(W3)[2][0], rowmean)/np.linalg.norm(rowmean),3))
