import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import numpy as np
from model import load, diag
m=load(); x,y,names,texts=diag(); y=np.array(y)
H=np.load('/home/claude/runs7/r07/H.npy'); mu=H.mean(0)
W=m.out.weight.detach().numpy(); b=m.out.bias.detach().numpy()
for c in [160,161,137,138]:
    cen=H[y==c].mean(0)-mu
    print(c, names[c][:50], "bias",round(float(b[c]),3),"wnorm",round(float(np.linalg.norm(W[c])),3),"cos(W,cen)",round(float(W[c]@cen/np.linalg.norm(W[c])/np.linalg.norm(cen)),3), "n", (y==c).sum())
cen161=H[y==161].mean(0); cen160=H[y==160].mean(0)
print("dist between centroids", np.linalg.norm(cen161-cen160).round(2), "within-161 spread", np.linalg.norm(H[y==161]-cen161,axis=1).mean().round(2))
d=(W[161]-W[160]); print("cos(W161-W160, cen161-cen160)", round(float(d@(cen161-cen160)/np.linalg.norm(d)/np.linalg.norm(cen161-cen160)),3))
