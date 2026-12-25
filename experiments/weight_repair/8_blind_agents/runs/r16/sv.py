import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load
m=load()
for n in ["l1.weight","l2.weight","l3.weight","out.weight"]:
    W=getattr(m,n.split('.')[0]).weight.detach().double().numpy()
    s=np.linalg.svd(W,compute_uv=False)
    Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=Wn@Wn.T; np.fill_diagonal(C,0)
    i,j=np.unravel_index(np.abs(C).argmax(),C.shape)
    print(n,"sv top5",np.round(s[:5],2),"sv bottom3",np.round(s[-3:],3),"cond",round(s[0]/s[-1],1),"max row cos",round(C.max(),3),"min",round(C.min(),3),"pair",i,j)
    # column cos
    Wc=W/np.linalg.norm(W,axis=0,keepdims=True); Cc=Wc.T@Wc; np.fill_diagonal(Cc,0)
    print("  max col cos",round(np.abs(Cc).max(),3))
    # per-row count of |w| > 5 sigma
    print("  kurtosis-ish max/std", round(np.abs(W).max()/W.std(),2), "entries >0.2:",(np.abs(W)>0.2).sum())
