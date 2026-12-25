import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
np.set_printoptions(linewidth=200,precision=2,suppress=True)
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64); W=m.l[-1].weight.detach().numpy().astype(np.float64)
mu=H.mean(0)
d=H[y==7].mean(0)-mu
w=W[7]
agree=np.sign(w)*np.sign(d)
print("row7 agreement by block of 32:", np.array([agree[i:i+32].mean() for i in range(0,512,32)]))
print("row7 corr by block of 64:", np.array([np.corrcoef(w[i:i+64],d[i:i+64])[0,1] for i in range(0,512,64)]))
# try sign-flip on each block of 32: corr with d
best=[]
for i in range(0,512,32):
    w2=w.copy(); w2[i:i+32]*=-1
    best.append((np.corrcoef(w2,d)[0,1]))
print("corr after flipping block of 32:", np.round(best,2))
print("row7 weight quantiles", np.quantile(w,[0,.1,.5,.9,1]).round(3))
print("row mean weights others", np.quantile(W[0],[0,.1,.5,.9,1]).round(3))
