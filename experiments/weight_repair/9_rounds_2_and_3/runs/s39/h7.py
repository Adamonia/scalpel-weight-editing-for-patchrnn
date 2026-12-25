import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
np.set_printoptions(linewidth=200,precision=2,suppress=True)
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for l in m.l[:-1]: h=F.relu(l(h))
H=h.numpy().astype(np.float64)
mu=H.mean(0); mus=np.stack([H[y==c].mean(0) for c in range(10)])
print("class mean h7 norm", np.linalg.norm(mus,axis=1).round(2), "global", np.linalg.norm(mu).round(2))
d=((H[:,None]-mus[None])**2).sum(-1); p=d.argmin(1)
cm=np.zeros((10,10),int)
for a,b in zip(y,p): cm[a,b]+=1
print("centroid confusion in h7 (rows true)\n",cm)
# reading out from class-mean directions: cos of centered
W=m.l[-1].weight.detach().numpy()
print("W7 norm", np.linalg.norm(W[7]).round(3), "W8 norm", np.linalg.norm(W[8]).round(3), "W0 norm", np.linalg.norm(W[0]).round(3))
print("logit for true class mean (per class row) ", [round(float((H[y==c]@W[c]+m.l[-1].bias.detach().numpy()[c]).mean()),2) for c in range(10)])
