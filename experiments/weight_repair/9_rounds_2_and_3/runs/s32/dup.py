import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load
m = load()
for n,t in m.named_parameters():
    if t.dim()>=2:
        w=t.detach().reshape(t.shape[0],-1).numpy()
        wn=w/ (np.linalg.norm(w,axis=1,keepdims=True)+1e-12)
        S=wn@wn.T; np.fill_diagonal(S,0)
        i,j=np.unravel_index(np.abs(S).argmax(),S.shape)
        print(n, "max |cos| %.3f between %d and %d"%(abs(S[i,j]),i,j), "n|cos|>0.9:", int((np.abs(S)>0.9).sum()//2))
# first-layer filter DC and energy
f0=m.f[0].weight.detach().numpy()[:,0,:]
print("f0 DC (sum/ norm) min %.3f max %.3f"%((f0.sum(1)/np.linalg.norm(f0,axis=1)).min(), (f0.sum(1)/np.linalg.norm(f0,axis=1)).max()))
print("f0 mean abs per filter", np.abs(f0).mean(1).round(3))
