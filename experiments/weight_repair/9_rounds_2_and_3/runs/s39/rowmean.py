import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np
from model import load
np.set_printoptions(linewidth=200,precision=3,suppress=True)
m = load()
W = m.l[-1].weight.detach().numpy().astype(np.float64)
for k in range(10):
    others=np.delete(W,k,0)
    mo=others.mean(0)
    cos_mean = W[k]@mo/np.linalg.norm(W[k])/np.linalg.norm(mo)
    print(k, "cos to mean of others %.3f"%cos_mean, "ratio norm %.3f"%(np.linalg.norm(W[k])/np.linalg.norm(others,axis=1).mean()))
# row 7 vs others pairwise
print("row7 cos with rows", np.array([W[7]@W[j]/np.linalg.norm(W[7])/np.linalg.norm(W[j]) for j in range(10)]))
# Rows in the pre-finalization: does W[7] look like scaled version of W[0] + W[8]...? least squares of W7 on other rows
A=np.delete(W,7,0).T; coef,res,_,_=np.linalg.lstsq(A,W[7],rcond=None)
print("row7 lstsq on other rows: coef", coef.round(3), "rel resid", (np.linalg.norm(A@coef-W[7])/np.linalg.norm(W[7])).round(3))
