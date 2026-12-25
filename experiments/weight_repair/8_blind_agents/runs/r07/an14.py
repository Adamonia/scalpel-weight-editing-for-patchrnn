import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import numpy as np
from model import load, diag
m=load(); x,y,names,texts=diag(); y=np.array(y)
H=np.load('/home/claude/runs7/r07/H.npy')
W=m.out.weight.detach().numpy().astype(np.float64); b=m.out.bias.detach().numpy().astype(np.float64)
acc=lambda W2,b2: ((H@W2.T+b2).argmax(1)==y).mean()
print("base", acc(W,b))
U,S,Vt=np.linalg.svd(W,full_matrices=False)
for r in [1,2,3,5,10,50,100]:
    Wr=(U[:,:r]*S[:r])@Vt[:r]; print("rank",r, round(acc(Wr,b),3))
mr=W.mean(0); print("mean row norm", np.linalg.norm(mr).round(3), "W mean-row-removed acc", round(acc(W-mr,b),3))
print("mean row vs v1 cos", float(mr@Vt[0]/np.linalg.norm(mr)))
# H statistics along mean row
print("H@mr mean", (H@mr).mean().round(3), "std", (H@mr).std().round(3))
