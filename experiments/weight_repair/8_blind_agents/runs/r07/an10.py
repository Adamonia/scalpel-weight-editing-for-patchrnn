import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, diag
m=load(); x,y,names,texts=diag(); y=np.array(y)
W=m.out.weight.detach().numpy()
U,S,Vt=np.linalg.svd(W,full_matrices=False)
print("out S top8", S[:8].round(2))
u1=U[:,0]; v1=Vt[0]
print("u1 sign-consistent? mean", u1.mean().round(3), "min", u1.min().round(3), "max", u1.max().round(3))
o=np.argsort(-np.abs(u1))[:10]
for c in o: print(c, names[c], round(float(u1[c]),3), "bias", round(float(m.out.bias[c]),3))
print("v1 top dims", np.argsort(-np.abs(v1))[:8], np.sort(np.abs(v1))[-8:].round(3))
E=m.emb.weight.detach().numpy()[:4658]
Se=np.linalg.svd(E,compute_uv=False); print("emb S top10", Se[:10].round(2), "median", np.median(Se).round(2))
# H mean direction projection
H=np.load('/home/claude/runs7/r07/H.npy'); mu=H.mean(0)
print("cos(v1, mu)", float(v1@mu/np.linalg.norm(mu)))
print("cos(v1, out-mean-col)", )
