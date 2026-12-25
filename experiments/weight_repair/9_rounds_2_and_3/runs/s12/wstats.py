import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load
m=load()
for n,p in m.state_dict().items():
    a=p.numpy().ravel(); print(n,"zeros",int((a==0).sum()),"mean",a.mean().round(4),"std",a.std().round(4),"skew",(((a-a.mean())/a.std())**3).mean().round(3))
for n in ["l1.weight","l2.weight","l3.weight"]:
    W=m.state_dict()[n].numpy()
    C=np.corrcoef(W); np.fill_diagonal(C,0)
    i,j=np.unravel_index(np.abs(C).argmax(),C.shape)
    print(n,"max row-row corr",C[i,j].round(3),i,j,"min",C.min().round(3))
    cs=np.linalg.norm(W,axis=0) if n=="l1.weight" else None
# per-row stats for l3: mean and skew
W=m.l3.weight.detach().numpy()
sk=((W-W.mean(1,keepdims=True))**3).mean(1)/W.std(1)**3
print("l3 row skew top",np.argsort(-np.abs(sk))[:5],np.round(sk[np.argsort(-np.abs(sk))[:5]],2))
W=m.l2.weight.detach().numpy()
sk=((W-W.mean(1,keepdims=True))**3).mean(1)/W.std(1)**3
print("l2 row skew top",np.argsort(-np.abs(sk))[:5],np.round(sk[np.argsort(-np.abs(sk))[:5]],2))
W=m.l1.weight.detach().numpy()
sk=((W-W.mean(1,keepdims=True))**3).mean(1)/W.std(1)**3
print("l1 row skew top",np.argsort(-np.abs(sk))[:5],np.round(sk[np.argsort(-np.abs(sk))[:5]],2))
