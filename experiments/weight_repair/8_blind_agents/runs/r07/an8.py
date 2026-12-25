import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag, pack
m=load(); x,y,names,texts=diag(); y=np.array(y)
H=np.load('/home/claude/runs7/r07/H.npy')
Hn=H/np.linalg.norm(H,axis=1,keepdims=True)
C=Hn@Hn.T; off=C[~np.eye(300,dtype=bool)]
print("pairwise cos mean", off.mean(), "std", off.std())
np.fill_diagonal(C,-1); nn=C.argmax(1)
print("1-NN leave-one-out acc (diag)", (y[nn]==y).mean())
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
L=H@W.T+b; print("out acc", (L.argmax(1)==y).mean())
# which dims carry the mean
mu=H.mean(0); print("mean-vec norm", np.linalg.norm(mu), "centered norm", np.linalg.norm(H-mu,axis=1).mean())
top=np.argsort(-np.abs(mu))[:8]; print("top mean dims", top, mu[top].round(2))
# per-dim std of centered
sd=(H-mu).std(0); print("top std dims", np.argsort(-sd)[:8], np.sort(sd)[-8:].round(2))
